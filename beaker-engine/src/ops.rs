//! All operators except for products.

use crate::math::*;

/// Up to four dimensions and, for each array, how far apart the numbers are in each dimension
pub type Four = [usize; 4];

/// Calls `line` with the places of each innermost line of two arrays.
#[inline(always)]
unsafe fn lines<const N: usize>(size: Four, steps: [Four; N], mut line: impl FnMut([usize; N])) {
    for i in 0..size[0] {
        for j in 0..size[1] {
            for k in 0..size[2] {
                line(core::array::from_fn(|n| {
                    i * steps[n][0] + j * steps[n][1] + k * steps[n][2]
                }));
            }
        }
    }
}

#[inline(never)]
pub unsafe fn copy(from: *const f32, to: *mut f32, size: Four, steps: [Four; 2]) {
    let [from_step, to_step] = [steps[0][3], steps[1][3]];
    lines(size, steps, |[a, b]| {
        let (mut a, mut b) = (from.add(a), to.add(b));
        if from_step == 1 && to_step == 1 {
            return map(a, b, size[3], |x| x);
        }
        for _ in 0..size[3] {
            *b = *a;
            (a, b) = (a.add(from_step), b.add(to_step));
        }
    })
}

#[inline(always)]
unsafe fn combine_with(
    a: *const f32,
    b: *const f32,
    to: *mut f32,
    size: Four,
    steps: [Four; 3],
    function: impl Fn(v128, v128) -> v128,
) {
    let [a_step, b_step, to_step] = [steps[0][3], steps[1][3], steps[2][3]];
    lines(size, steps, |[x, y, z]| {
        let (mut x, mut y, mut z) = (a.add(x), b.add(y), to.add(z));
        let mut left = size[3];
        if to_step == 1 && a_step <= 1 && b_step <= 1 {
            while left >= 4 {
                let one = if a_step == 1 {
                    v128_load(x.cast())
                } else {
                    v128_load32_splat(x.cast())
                };
                let two = if b_step == 1 {
                    v128_load(y.cast())
                } else {
                    v128_load32_splat(y.cast())
                };
                v128_store(z.cast(), function(one, two));
                (x, y, z) = (x.add(4 * a_step), y.add(4 * b_step), z.add(4));
                left -= 4;
            }
        }
        for _ in 0..left {
            *z = f32x4_extract_lane::<0>(function(
                v128_load32_splat(x.cast()),
                v128_load32_splat(y.cast()),
            ));
            (x, y, z) = (x.add(a_step), y.add(b_step), z.add(to_step));
        }
    })
}

#[inline(never)]
pub unsafe fn combine(
    kind: usize,
    a: *const f32,
    b: *const f32,
    to: *mut f32,
    size: Four,
    steps: [Four; 3],
) {
    let one = f32x4_splat(1.0);
    match kind {
        0 => combine_with(a, b, to, size, steps, |x, y| f32x4_add(x, y)),
        1 => combine_with(a, b, to, size, steps, |x, y| f32x4_sub(x, y)),
        2 => combine_with(a, b, to, size, steps, |x, y| f32x4_mul(x, y)),
        3 => combine_with(a, b, to, size, steps, |x, y| f32x4_div(x, y)),
        4 => combine_with(a, b, to, size, steps, |x, y| f32x4_min(x, y)),
        5 => combine_with(a, b, to, size, steps, |x, y| f32x4_max(x, y)),
        _ => combine_with(a, b, to, size, steps, |x, y| v128_and(one, f32x4_gt(x, y))),
    }
}

/// Functions that are used for few numbers
#[inline(never)]
pub unsafe fn slow_map(kind: usize, from: *const f32, to: *mut f32, size: Four, steps: [Four; 2]) {
    let function = match kind {
        0 => libm::logf,
        1 => libm::sinf,
        2 => libm::cosf,
        3 => libm::fabsf,
        4 => libm::sqrtf,
        _ => libm::expf,
    };
    lines(size, steps, |[a, b]| {
        for i in 0..size[3] {
            *to.add(b + i * steps[1][3]) = function(*from.add(a + i * steps[0][3]));
        }
    })
}

/// The softmax of one line
#[inline(never)]
pub unsafe fn softmax(from: *const f32, line: *mut f32, count: usize) {
    let mut most = f32x4_splat(f32::NEG_INFINITY);
    let whole = count / 4 * 4;
    for i in (0..whole).step_by(4) {
        most = f32x4_pmax(most, v128_load(from.add(i).cast()));
    }
    let mut most = f32x4_extract_lane::<0>(most)
        .max(f32x4_extract_lane::<1>(most))
        .max(f32x4_extract_lane::<2>(most).max(f32x4_extract_lane::<3>(most)));
    for i in whole..count {
        most = most.max(*from.add(i));
    }
    let most = f32x4_splat(most);
    map(from, line, count, |x| exp(f32x4_sub(x, most)));
    let mut total = f32x4_splat(0.0);
    for i in (0..whole).step_by(4) {
        total = f32x4_add(total, v128_load(line.add(i).cast()));
    }
    let mut total = sum(total);
    for i in whole..count {
        total += *line.add(i);
    }
    let factor = f32x4_splat(1.0 / total);
    map(line, line, count, |x| f32x4_mul(x, factor));
}

/// Layer normalization of one line, whose length is a multiple of 4
#[inline(never)]
pub unsafe fn normalize(
    from: *const f32,
    to: *mut f32,
    count: usize,
    scale: *const f32,
    bias: *const f32,
    epsilon: f32,
) {
    let mut total = f32x4_splat(0.0);
    for i in (0..count).step_by(4) {
        total = f32x4_add(total, v128_load(from.add(i).cast()));
    }
    let mean = f32x4_splat(sum(total) / count as f32);
    let mut squares = f32x4_splat(0.0);
    for i in (0..count).step_by(4) {
        let x = f32x4_sub(v128_load(from.add(i).cast()), mean);
        squares = madd(x, x, squares);
    }
    let factor = f32x4_splat(1.0 / libm::sqrtf(sum(squares) / count as f32 + epsilon));
    for i in (0..count).step_by(4) {
        let x = f32x4_mul(f32x4_sub(v128_load(from.add(i).cast()), mean), factor);
        let y = madd(
            x,
            v128_load(scale.add(i).cast()),
            v128_load(bias.add(i).cast()),
        );
        v128_store(to.add(i).cast(), y);
    }
}

#[inline(never)]
pub unsafe fn fill(to: *mut f32, size: Four, steps: Four, value: f32) {
    lines(size, [steps], |[at]| {
        for i in 0..size[3] {
            *to.add(at + i * steps[3]) = value;
        }
    })
}

/// The largest value of a few points around each pixel, with the channels next to each other: `points` are their offsets.
#[inline(never)]
pub unsafe fn largest(
    input: *const f32,
    output: *mut f32,
    size: [usize; 3],
    steps: [[usize; 2]; 2],
    points: &[u32],
) {
    let [height, width, channels] = size;
    for row in 0..height {
        for column in 0..width {
            let input = input.add(row * steps[0][0] + column * steps[0][1]);
            let output = output.add(row * steps[1][0] + column * steps[1][1]);
            for channel in (0..channels).step_by(4) {
                let mut most = load(input.add(points[0] as usize + channel), channels - channel);
                for &point in &points[1..] {
                    most = f32x4_pmax(
                        most,
                        load(input.add(point as usize + channel), channels - channel),
                    );
                }
                store(output.add(channel), most, channels - channel);
            }
        }
    }
}

/// Scales a picture with linear interpolation. `rows` and `columns` have two indices and the share of the second one for each row
/// and column of the output.
#[inline(never)]
pub unsafe fn resize(
    input: *const f32,
    output: *mut f32,
    steps: [usize; 2],
    [columns_in, channels]: [usize; 2],
    rows: &[u32],
    columns: &[u32],
) {
    let mix = |a, b, share| madd(f32x4_sub(b, a), share, a);
    for (number, &[above, below, down]) in rows.as_chunks().0.iter().enumerate() {
        let mut output = output.add(number * steps[0]);
        let lines = [above, below].map(|row| input.add(row as usize * columns_in * channels));
        let down = f32::from_bits(down);
        for &[left, right, across] in columns.as_chunks().0 {
            let [a, b] = [left, right].map(|column| column as usize * channels);
            let across = f32::from_bits(across);
            if down == 0.0 && across == 0.0 {
                map(lines[0].add(a), output, channels, |x| x);
            } else {
                let (down, across) = (f32x4_splat(down), f32x4_splat(across));
                for i in (0..channels).step_by(4) {
                    let left = channels - i;
                    let [above, below] = lines.map(|line| {
                        mix(
                            load(line.add(a + i), left),
                            load(line.add(b + i), left),
                            across,
                        )
                    });
                    store(output.add(i), mix(above, below, down), left);
                }
            }
            output = output.add(steps[1]);
        }
    }
}

/// The `most` largest numbers of a line, the largest first, and their places. Of equal numbers, the first one comes first.
#[inline(never)]
pub unsafe fn largest_first(
    line: *const f32,
    count: usize,
    values: *mut f32,
    places: *mut f32,
    most: usize,
) {
    let mut known = 0;
    for place in 0..count {
        let value = *line.add(place);
        let is_among_them = known < most || value > *values.add(most - 1);
        if !is_among_them {
            continue;
        }
        let mut at = if known == most { most - 1 } else { known };
        known = most.min(known + 1);
        while at > 0 && value > *values.add(at - 1) {
            *values.add(at) = *values.add(at - 1);
            *places.add(at) = *places.add(at - 1);
            at -= 1;
        }
        *values.add(at) = value;
        *places.add(at) = place as f32;
    }
}

/// Samples a picture of `size` rows and columns, whose channels are next to each other, at a place from -1 to 1. It is 0 outside.
#[inline(never)]
pub unsafe fn sample(
    input: *const f32,
    steps: [usize; 2],
    size: [usize; 2],
    x: f32,
    y: f32,
    output: *mut f32,
    channels: usize,
) {
    let x = ((x + 1.0) * size[1] as f32 - 1.0) / 2.0;
    let y = ((y + 1.0) * size[0] as f32 - 1.0) / 2.0;
    let (left, top) = (libm::floorf(x), libm::floorf(y));
    let (right_share, bottom_share) = (x - left, y - top);
    core::slice::from_raw_parts_mut(output, channels).fill(0.0);
    for (i, vertical) in [1.0 - bottom_share, bottom_share].into_iter().enumerate() {
        for (j, horizontal) in [1.0 - right_share, right_share].into_iter().enumerate() {
            let (row, column) = (top + i as f32, left + j as f32);
            if !(row >= 0.0 && column >= 0.0 && row < size[0] as f32 && column < size[1] as f32) {
                continue;
            }
            let from = input.add(row as usize * steps[0] + column as usize * steps[1]);
            let share = f32x4_splat(vertical * horizontal);
            for c in (0..channels).step_by(4) {
                let sum = madd(
                    load(from.add(c), channels - c),
                    share,
                    load(output.add(c), channels - c),
                );
                store(output.add(c), sum, channels - c);
            }
        }
    }
}

/// Copies 8-bit weights with a factor for each number of the dimension in the middle, or one for all if `step` is 0.
#[inline(never)]
pub unsafe fn unpack(
    mut from: *const i8,
    mut to: *mut f32,
    [outer, count, inner]: [usize; 3],
    factors: *const f32,
    step: usize,
) {
    for _ in 0..outer {
        for i in 0..count {
            let factor = *factors.add(i * step);
            for j in 0..inner {
                *to.add(j) = *from.add(j) as f32 * factor;
            }
            (from, to) = (from.add(inner), to.add(inner));
        }
    }
}
