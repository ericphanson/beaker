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

/// The softmax of one line, in place
pub unsafe fn softmax(line: *mut f32, count: usize) {
    let mut most = f32x4_splat(f32::NEG_INFINITY);
    let whole = count / 4 * 4;
    for i in (0..whole).step_by(4) {
        most = f32x4_pmax(most, v128_load(line.add(i).cast()));
    }
    let mut most = f32x4_extract_lane::<0>(most).max(f32x4_extract_lane::<1>(most)).max(f32x4_extract_lane::<2>(most).max(f32x4_extract_lane::<3>(most)));
    for i in whole..count {
        most = most.max(*line.add(i));
    }
    let most = f32x4_splat(most);
    map(line, line, count, |x| exp(f32x4_sub(x, most)));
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

/// Copies 8-bit weights of `size` rows and columns, times a factor for each row or column.
pub unsafe fn unpack(from: *const i8, to: *mut f32, size: [usize; 2], factors: *const f32, steps: [usize; 2]) {
    for i in 0..size[0] {
        for j in 0..size[1] {
            *to.add(i * size[1] + j) = *from.add(i * size[1] + j) as f32 * *factors.add(i * steps[0] + j * steps[1]);
        }
    }
}
