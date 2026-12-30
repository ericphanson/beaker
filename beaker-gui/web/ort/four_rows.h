// The inner loop of matrix products for ARM processors, which build.sh adds to ONNX Runtime. Its own loop computes two rows
// at a time, with separate instructions to multiply and to add. ARM processors have registers for four rows, and can do both
// at once.

#pragma once

template <bool ZeroMode>
void MlasSgemmFourRows(const float* A, const float* B, float* C, size_t CountK, size_t CountN, size_t lda, size_t ldc,
                       float alpha) {
    const v128_t scale = wasm_f32x4_splat(alpha);
    for (;; C += 16, CountN -= 16) {
        v128_t sums[4][4] = {};
        const float* a = A;
        for (size_t k = 0; k < CountK; k++, a++, B += 16) {
            const v128_t b[4] = {wasm_v128_load(B), wasm_v128_load(B + 4), wasm_v128_load(B + 8), wasm_v128_load(B + 12)};
#pragma clang loop unroll(full)
            for (size_t row = 0; row < 4; row++) {
                const v128_t factor = wasm_v128_load32_splat(a + row * lda);
#pragma clang loop unroll(full)
                for (size_t j = 0; j < 4; j++) sums[row][j] = wasm_f32x4_relaxed_madd(b[j], factor, sums[row][j]);
            }
        }
        for (size_t row = 0; row < 4; row++) {
            float block[16];
            float* c = C + row * ldc;
            for (size_t j = 0; j < 4; j++) {
                v128_t sum = wasm_f32x4_mul(sums[row][j], scale);
                if (!ZeroMode && CountN >= 16) sum = wasm_f32x4_add(sum, wasm_v128_load(c + 4 * j));
                wasm_v128_store((CountN >= 16 ? c : block) + 4 * j, sum);
            }
            if (CountN < 16) {
                for (size_t j = 0; j < CountN; j++) c[j] = ZeroMode ? block[j] : c[j] + block[j];
            }
        }
        if (CountN <= 16) return;
    }
}
