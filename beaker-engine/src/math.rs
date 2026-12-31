//! Four numbers at a time.

pub use core::arch::wasm32::*;

/// a * b + c. Relaxed SIMD has one instruction for it, which rounds once.
#[inline(always)]
pub fn madd(a: v128, b: v128, c: v128) -> v128 {
    #[cfg(target_feature = "relaxed-simd")]
    return f32x4_relaxed_madd(a, b, c);
    #[cfg(not(target_feature = "relaxed-simd"))]
    f32x4_add(f32x4_mul(a, b), c)
}

/// Processors with 64-bit ARM have 32 registers for vectors, and others have 16. They differ from x86 in the sign of the NaN that
/// they compute, and from 32-bit ARM in browsers in that they round only once when they multiply and add.
pub fn has_many_registers() -> bool {
    use core::hint::black_box;
    let [a, b] = [f32::INFINITY; 2].map(black_box);
    if black_box(a - b).is_sign_negative() {
        return false;
    }
    let (a, minus_rounded) = (
        black_box(1.0 + 1.0 / 4096.0),
        black_box(-(1.0 + 1.0 / 2048.0)),
    );
    let rest = madd(f32x4_splat(a), f32x4_splat(a), f32x4_splat(minus_rounded));
    cfg!(not(target_feature = "relaxed-simd")) || f32x4_extract_lane::<0>(rest) != 0.0
}

/// The polynomial with these factors, the one of the highest power first.
#[inline(always)]
fn polynomial<const N: usize>(x: v128, factors: [f32; N]) -> v128 {
    let mut sum = f32x4_splat(factors[0]);
    for &factor in &factors[1..] {
        sum = madd(sum, x, f32x4_splat(factor));
    }
    sum
}

#[inline(always)]
pub fn exp(x: v128) -> v128 {
    let x = f32x4_pmax(f32x4_splat(-87.3), f32x4_pmin(f32x4_splat(88.0), x));
    let power = f32x4_nearest(f32x4_mul(x, f32x4_splat(core::f32::consts::LOG2_E)));
    let rest = madd(power, f32x4_splat(-0.693_145_75), x);
    let rest = madd(power, f32x4_splat(-1.428_606_8e-6), rest);
    let factors = [
        1.0 / 720.0,
        1.0 / 120.0,
        1.0 / 24.0,
        1.0 / 6.0,
        0.5,
        1.0,
        1.0,
    ];
    let power = i32x4_shl(
        i32x4_add(i32x4_trunc_sat_f32x4(power), i32x4_splat(127)),
        23,
    );
    f32x4_mul(polynomial(rest, factors), power)
}

#[inline(always)]
pub fn sigmoid(x: v128) -> v128 {
    let one = f32x4_splat(1.0);
    f32x4_div(one, f32x4_add(one, exp(f32x4_neg(x))))
}

#[inline(always)]
pub fn erf(x: v128) -> v128 {
    let size = f32x4_abs(x);
    let square = f32x4_mul(x, x);
    let small = [
        -5.967_617e-4,
        4.991_194_2e-3,
        -2.676_813_5e-2,
        0.112_819_925,
        -0.376_125_34,
        0.128_379_17,
    ];
    let small = madd(polynomial(square, small), x, x);
    let large = [
        -1.728_534_7e-5,
        3.831_971_3e-4,
        -3.883_964_4e-3,
        2.425_462_2e-2,
        -0.106_777_88,
        -0.634_846_7,
        -0.128_717_51,
    ];
    let large = f32x4_sub(madd(polynomial(size, large), size, f32x4_splat(0.0)), size);
    let large = f32x4_sub(f32x4_splat(1.0), exp(large));
    let large = v128_or(large, v128_and(x, f32x4_splat(-0.0)));
    v128_bitselect(large, small, f32x4_gt(size, f32x4_splat(0.927_734_4)))
}

#[inline(always)]
pub fn gelu(x: v128) -> v128 {
    let half = f32x4_mul(x, f32x4_splat(0.5));
    madd(
        half,
        erf(f32x4_mul(x, f32x4_splat(core::f32::consts::FRAC_1_SQRT_2))),
        half,
    )
}

/// The first `count` of four numbers, or all of them if it is larger
#[inline(always)]
pub unsafe fn load(from: *const f32, count: usize) -> v128 {
    match count {
        1 => v128_load32_zero(from.cast()),
        2 => v128_load64_zero(from.cast()),
        3 => v128_load32_lane::<2>(v128_load64_zero(from.cast()), from.add(2).cast()),
        _ => v128_load(from.cast()),
    }
}

#[inline(always)]
pub unsafe fn store(to: *mut f32, value: v128, count: usize) {
    match count {
        1 => v128_store32_lane::<0>(value, to.cast()),
        2 => v128_store64_lane::<0>(value, to.cast()),
        3 => {
            v128_store64_lane::<0>(value, to.cast());
            v128_store32_lane::<2>(value, to.add(2).cast())
        }
        _ => v128_store(to.cast(), value),
    }
}

/// Replaces each number of `to` by a function of the one in `from`.
#[inline(always)]
pub unsafe fn map(from: *const f32, to: *mut f32, count: usize, function: impl Fn(v128) -> v128) {
    let mut at = 0;
    while at + 4 <= count {
        v128_store(to.add(at).cast(), function(v128_load(from.add(at).cast())));
        at += 4;
    }
    if at < count {
        store(
            to.add(at),
            function(load(from.add(at), count - at)),
            count - at,
        );
    }
}

#[inline(always)]
pub fn sum(x: v128) -> f32 {
    f32x4_extract_lane::<0>(x)
        + f32x4_extract_lane::<1>(x)
        + f32x4_extract_lane::<2>(x)
        + f32x4_extract_lane::<3>(x)
}
