// The inner loop of matrix products, which build.sh puts in the place of ONNX Runtime's. That one always computes two
// rows and two steps at a time, which needs more registers than x86 processors have, and it leaves half of those of ARM
// processors unused. Measured with evaluation/web/models/loops.py, in 10^9 multiplications a second:
//
//   |                        | EPYC 7763 | Neoverse N2 | Apple M1 |
//   | ONNX Runtime           |        11 |          10 |       20 |
//   | two rows, one step     |        17 |          11 |       20 |
//   | the same, fused        |        22 |          13 |       23 |
//   | four rows, fused       |        12 |          17 |       31 |

#include <algorithm>
#include <cmath>

#include "mlasi.h"

// Relaxed SIMD can multiply and add with one instruction.
static inline v128_t MultiplyAdd(v128_t a, v128_t b, v128_t c) {
#if defined(__wasm_relaxed_simd__)
    return wasm_f32x4_relaxed_madd(a, b, c);
#else
    return wasm_f32x4_add(wasm_f32x4_mul(a, b), c);
#endif
}

template <bool ZeroMode, size_t Rows>
static size_t MultiplyRows(const float* A, const float* B, float* C, size_t CountK, size_t CountN, size_t lda, size_t ldc,
                           float alpha) {
    const v128_t scale = wasm_f32x4_splat(alpha);
    for (;; C += 16, CountN -= 16) {
        v128_t sums[Rows][4] = {};
        const float* a = A;
#pragma clang loop unroll(disable)
        for (size_t k = 0; k < CountK; k++, a++, B += 16) {
            const v128_t b[4] = {wasm_v128_load(B), wasm_v128_load(B + 4), wasm_v128_load(B + 8), wasm_v128_load(B + 12)};
            for (size_t row = 0; row < Rows; row++) {
                const v128_t factor = wasm_v128_load32_splat(a + row * lda);
                for (size_t j = 0; j < 4; j++) sums[row][j] = MultiplyAdd(b[j], factor, sums[row][j]);
            }
        }
        const size_t count = std::min<size_t>(CountN, 16);
        for (size_t row = 0; row < Rows; row++) {
            float rest[16];
            float* c = C + row * ldc;
            for (size_t j = 0; j < 4; j++) {
                v128_t sum = wasm_f32x4_mul(sums[row][j], scale);
                if (!ZeroMode && count == 16) sum = wasm_f32x4_add(sum, wasm_v128_load(c + 4 * j));
                wasm_v128_store((count == 16 ? c : rest) + 4 * j, sum);
            }
            if (count == 16) continue;
            for (size_t j = 0; j < count; j++) c[j] = ZeroMode ? rest[j] : c[j] + rest[j];
        }
        if (CountN <= 16) return Rows;
    }
}

// Processors with 64-bit ARM have 32 registers for vectors, and others have 16. They differ from x86 in the sign of the NaN
// that they compute, and from 32-bit ARM in browsers in that they round only once when they multiply and add.
static const bool HasManyRegisters = [] {
    volatile float infinity = INFINITY;
    if (std::signbit(infinity - infinity)) return false;
#if defined(__wasm_relaxed_simd__)
    volatile float a = 1 + 0x1p-12f, minus_rounded = -(1 + 0x1p-11f);
    const v128_t rest = MultiplyAdd(wasm_f32x4_splat(a), wasm_f32x4_splat(a), wasm_f32x4_splat(minus_rounded));
    return wasm_f32x4_extract_lane(rest, 0) != 0;
#else
    return true;
#endif
}();

template <bool ZeroMode>
static size_t Multiply(const float* A, const float* B, float* C, size_t CountK, size_t CountM, size_t CountN, size_t lda,
                       size_t ldc, float alpha) {
    const auto multiply = CountM >= 4 && HasManyRegisters ? MultiplyRows<ZeroMode, 4>
                          : CountM >= 2                   ? MultiplyRows<ZeroMode, 2>
                                                          : MultiplyRows<ZeroMode, 1>;
    return multiply(A, B, C, CountK, CountN, lda, ldc, alpha);
}

// Both return the number of rows that they have computed. The first one replaces C, and the second one adds to it.
size_t MLASCALL MlasSgemmKernelZero(const float* A, const float* B, float* C, size_t CountK, size_t CountM, size_t CountN,
                                    size_t lda, size_t ldc, float alpha) {
    return Multiply<true>(A, B, C, CountK, CountM, CountN, lda, ldc, alpha);
}

size_t MLASCALL MlasSgemmKernelAdd(const float* A, const float* B, float* C, size_t CountK, size_t CountM, size_t CountN,
                                   size_t lda, size_t ldc, float alpha) {
    return Multiply<false>(A, B, C, CountK, CountM, CountN, lda, ldc, alpha);
}
