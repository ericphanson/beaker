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
                line(core::array::from_fn(|n| i * steps[n][0] + j * steps[n][1] + k * steps[n][2]));
            }
        }
    }
}

pub unsafe fn copy(from: *const f32, to: *mut f32, size: Four, steps: [Four; 2]) {
    let [from_step, to_step] = [steps[0][3], steps[1][3]];
    lines(size, steps, |[a, b]| {
        let (mut a, mut b) = (from.add(a), to.add(b));
        if from_step == 1 && to_step == 1 {
            return core::ptr::copy_nonoverlapping(a, b, size[3]);
        }
        for _ in 0..size[3] {
            *b = *a;
            (a, b) = (a.add(from_step), b.add(to_step));
        }
    })
}

#[inline(always)]
unsafe fn combine_with(a: *const f32, b: *const f32, to: *mut f32, size: Four, steps: [Four; 3], function: impl Fn(v128, v128) -> v128) {
    let [a_step, b_step, to_step] = [steps[0][3], steps[1][3], steps[2][3]];
    lines(size, steps, |[x, y, z]| {
        let (mut x, mut y, mut z) = (a.add(x), b.add(y), to.add(z));
        let mut left = size[3];
        if to_step == 1 && a_step <= 1 && b_step <= 1 {
            while left >= 4 {
                let one = if a_step == 1 { v128_load(x.cast()) } else { v128_load32_splat(x.cast()) };
                let two = if b_step == 1 { v128_load(y.cast()) } else { v128_load32_splat(y.cast()) };
                v128_store(z.cast(), function(one, two));
                (x, y, z) = (x.add(4 * a_step), y.add(4 * b_step), z.add(4));
                left -= 4;
            }
        }
        for _ in 0..left {
            *z = f32x4_extract_lane::<0>(function(v128_load32_splat(x.cast()), v128_load32_splat(y.cast())));
            (x, y, z) = (x.add(a_step), y.add(b_step), z.add(to_step));
        }
    })
}

pub unsafe fn combine(kind: u32, a: *const f32, b: *const f32, to: *mut f32, size: Four, steps: [Four; 3]) {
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
pub unsafe fn slow_map(kind: u32, from: *const f32, to: *mut f32, size: Four, steps: [Four; 2]) {
    let function = match kind {
        0 => f32::ln,
        1 => f32::sin,
        2 => f32::cos,
        3 => f32::abs,
        4 => f32::sqrt,
        _ => f32::exp,
    };
    lines(size, steps, |[a, b]| {
        for i in 0..size[3] {
            *to.add(b + i * steps[1][3]) = function(*from.add(a + i * steps[0][3]));
        }
    })
}

/// The softmax of one line
pub unsafe fn softmax(from: *const f32, line: *mut f32, count: usize) {
    let mut most = f32x4_splat(f32::NEG_INFINITY);
    let whole = count / 4 * 4;
    for i in (0..whole).step_by(4) {
        most = f32x4_pmax(most, v128_load(from.add(i).cast()));
    }
    let mut most = f32x4_extract_lane::<0>(most).max(f32x4_extract_lane::<1>(most)).max(f32x4_extract_lane::<2>(most).max(f32x4_extract_lane::<3>(most)));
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
pub unsafe fn normalize(from: *const f32, to: *mut f32, count: usize, scale: *const f32, bias: *const f32, epsilon: f32) {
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
    let factor = f32x4_splat(1.0 / (sum(squares) / count as f32 + epsilon).sqrt());
    for i in (0..count).step_by(4) {
        let x = f32x4_mul(f32x4_sub(v128_load(from.add(i).cast()), mean), factor);
        let y = madd(x, v128_load(scale.add(i).cast()), v128_load(bias.add(i).cast()));
        v128_store(to.add(i).cast(), y);
    }
}

pub unsafe fn fill(to: *mut f32, count: usize, value: f32) {
    core::slice::from_raw_parts_mut(to, count).fill(value);
}

/// The largest value of a few points around each pixel, with the channels next to each other: `points` are their offsets.
pub unsafe fn largest(input: *const f32, output: *mut f32, size: [usize; 3], steps: [[usize; 2]; 2], points: &[usize]) {
    let [height, width, channels] = size;
    for row in 0..height {
        for column in 0..width {
            let input = input.add(row * steps[0][0] + column * steps[0][1]);
            let output = output.add(row * steps[1][0] + column * steps[1][1]);
            for channel in (0..channels).step_by(4) {
                let mut most = load(input.add(points[0] + channel), channels - channel);
                for &point in &points[1..] {
                    most = f32x4_pmax(most, load(input.add(point + channel), channels - channel));
                }
                store(output.add(channel), most, channels - channel);
            }
        }
    }
}

/// a + (b - a) * share, for numbers next to each other
unsafe fn mix(a: *const f32, b: *const f32, share: f32, to: *mut f32, count: usize) {
    let share = f32x4_splat(share);
    for i in (0..count).step_by(4) {
        let (one, two) = (load(a.add(i), count - i), load(b.add(i), count - i));
        store(to.add(i), madd(f32x4_sub(two, one), share, one), count - i);
    }
}

/// Scales a picture with linear interpolation. `rows` and `columns` have two indices and the share of the second one for each row
/// and column of the output.
pub unsafe fn resize(input: *const f32, output: *mut f32, columns_in: usize, channels: usize, rows: &[u32], columns: &[u32]) {
    let line = columns.len() / 3 * channels;
    let mut lines = vec![0f32; 2 * line];
    let mut known = [u32::MAX; 2];
    for (number, row) in rows.chunks_exact(3).enumerate() {
        for k in 0..2 {
            if known[k] == row[k] {
                continue;
            }
            if k == 0 && known[1] == row[0] {
                lines.copy_within(line.., 0);
            } else {
                let from = input.add(row[k] as usize * columns_in * channels);
                for (i, column) in columns.chunks_exact(3).enumerate() {
                    let [a, b] = [column[0], column[1]].map(|c| from.add(c as usize * channels));
                    mix(a, b, f32::from_bits(column[2]), lines.as_mut_ptr().add(k * line + i * channels), channels);
                }
            }
            known[k] = row[k];
        }
        mix(lines.as_ptr(), lines.as_ptr().add(line), f32::from_bits(row[2]), output.add(number * line), line);
    }
}

/// The `most` largest numbers of a line, the largest first, and their places
pub unsafe fn largest_first(line: &[f32], values: *mut f32, places: *mut f32, most: usize) {
    let mut order: Vec<u32> = (0..line.len() as u32).collect();
    let compare = |a: &u32, b: &u32| line[*b as usize].total_cmp(&line[*a as usize]).then(a.cmp(b));
    if most < order.len() {
        order.select_nth_unstable_by(most - 1, compare);
        order.truncate(most);
    }
    order.sort_unstable_by(compare);
    for (k, &place) in order.iter().enumerate() {
        *values.add(k) = line[place as usize];
        *places.add(k) = place as f32;
    }
}

/// Samples a picture of `size` rows and columns, whose channels are next to each other, at a place from -1 to 1. It is 0 outside.
pub unsafe fn sample(input: *const f32, steps: [usize; 2], size: [usize; 2], x: f32, y: f32, output: *mut f32, channels: usize) {
    let x = ((x + 1.0) * size[1] as f32 - 1.0) / 2.0;
    let y = ((y + 1.0) * size[0] as f32 - 1.0) / 2.0;
    let (left, top) = (x.floor(), y.floor());
    let (right_share, bottom_share) = (x - left, y - top);
    fill(output, channels, 0.0);
    for (i, vertical) in [1.0 - bottom_share, bottom_share].into_iter().enumerate() {
        for (j, horizontal) in [1.0 - right_share, right_share].into_iter().enumerate() {
            let (row, column) = (top + i as f32, left + j as f32);
            if !(row >= 0.0 && column >= 0.0 && row < size[0] as f32 && column < size[1] as f32) {
                continue;
            }
            let from = input.add(row as usize * steps[0] + column as usize * steps[1]);
            let share = f32x4_splat(vertical * horizontal);
            for c in (0..channels).step_by(4) {
                let sum = madd(load(from.add(c), channels - c), share, load(output.add(c), channels - c));
                store(output.add(c), sum, channels - c);
            }
        }
    }
}

/// Copies 8-bit weights of `size` rows and columns, times a factor for each row or column.
pub unsafe fn unpack(from: *const i8, to: *mut f32, size: [usize; 2], factors: *const f32, steps: [usize; 2]) {
    for i in 0..size[0] {
        for j in 0..size[1] {
            *to.add(i * size[1] + j) = *from.add(i * size[1] + j) as f32 * *factors.add(i * steps[0] + j * steps[1]);
        }
    }
}
