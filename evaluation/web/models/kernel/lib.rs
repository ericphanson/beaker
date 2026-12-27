//! How fast can one thread of a browser multiply matrices? The product that the detector spends half its time on: 1300 x 384 by 384 x 1536.
//! `plain` uses the SIMD that ONNX Runtime Web is built for, `fused` the "relaxed" fused multiply-add, `bytes` the relaxed 8-bit dot product.
#![allow(clippy::missing_safety_doc)]
use core::arch::wasm32::*;
const M: usize = 1296;
const K: usize = 384;
const N: usize = 1536;
const MR: usize = 6;
static mut A: [f32; M * K] = [0.0; M * K];
static mut B: [f32; K * N] = [0.0; K * N];
static mut C: [f32; M * N] = [0.0; M * N];
static mut A8: [i8; M * K] = [0; M * K];
static mut B8: [i8; K * N] = [0; K * N];
static mut C8: [i32; M * N] = [0; M * N];
// A lies packed in strips of 6 rows, B in strips of 8 columns
macro_rules! product {
    ($name:ident, $features:literal, $madd:expr) => {
        #[no_mangle]
        #[target_feature(enable = $features)]
        pub unsafe fn $name() {
            let (a, b, c) = (
                &raw const A as *const f32,
                &raw const B as *const f32,
                &raw mut C as *mut f32,
            );
            for j in 0..N / 8 {
                let b = b.add(j * 8 * K);
                for i in 0..M / MR {
                    let mut a = a.add(i * MR * K);
                    let mut b = b;
                    let mut s = [[f32x4_splat(0.0); 2]; MR];
                    for _ in 0..K {
                        let (x, y) = (
                            v128_load(b as *const v128),
                            v128_load(b.add(4) as *const v128),
                        );
                        for (r, s) in s.iter_mut().enumerate() {
                            let v = v128_load32_splat(a.add(r) as *const u32);
                            s[0] = $madd(v, x, s[0]);
                            s[1] = $madd(v, y, s[1]);
                        }
                        a = a.add(MR);
                        b = b.add(8);
                    }
                    for (r, s) in s.iter().enumerate() {
                        let c = c.add((i * MR + r) * N + j * 8);
                        v128_store(c as *mut v128, s[0]);
                        v128_store(c.add(4) as *mut v128, s[1]);
                    }
                }
            }
        }
    };
}
product!(plain, "simd128", |v, x, s| f32x4_add(s, f32x4_mul(v, x)));
product!(fused, "simd128,relaxed-simd", |v, x, s| f32x4_relaxed_madd(
    v, x, s
));
/// A in strips of 6 rows, 4 columns of a row together (0 to 127); B in strips of 4 columns, 4 rows of a column together.
#[no_mangle]
#[target_feature(enable = "simd128,relaxed-simd")]
pub unsafe fn bytes() {
    let (a, b, c) = (
        &raw const A8 as *const i8,
        &raw const B8 as *const i8,
        &raw mut C8 as *mut i32,
    );
    for j in 0..N / 4 {
        let b = b.add(j * 4 * K);
        for i in 0..M / MR {
            let mut a = a.add(i * MR * K);
            let mut b = b;
            let mut s = [i32x4_splat(0); MR];
            for _ in 0..K / 4 {
                let x = v128_load(b as *const v128);
                for (r, s) in s.iter_mut().enumerate() {
                    *s = i32x4_relaxed_dot_i8x16_i7x16_add(
                        x,
                        v128_load32_splat(a.add(4 * r) as *const u32),
                        *s,
                    );
                }
                a = a.add(4 * MR);
                b = b.add(16);
            }
            for (r, s) in s.iter().enumerate() {
                v128_store(c.add((i * MR + r) * N + j * 4) as *mut v128, *s);
            }
        }
    }
}
#[no_mangle]
pub unsafe fn fill() {
    let (a, b) = (&raw mut A as *mut f32, &raw mut B as *mut f32);
    for i in 0..M * K {
        *a.add(i) = (i % 97) as f32 / 97.0 - 0.5;
        *(&raw mut A8 as *mut i8).add(i) = (i % 127) as i8;
    }
    for i in 0..K * N {
        *b.add(i) = (i % 89) as f32 / 89.0 - 0.5;
        *(&raw mut B8 as *mut i8).add(i) = (i % 251) as u8 as i8;
    }
}
#[no_mangle]
pub unsafe fn at(i: usize) -> f32 {
    *(&raw const C as *const f32).add(i)
}
#[no_mangle]
pub unsafe fn at8(i: usize) -> i32 {
    *(&raw const C8 as *const i32).add(i)
}
