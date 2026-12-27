// The detector for the matrix hardware of the M5 GPU, through the tensor operations of Metal Performance Primitives.
// Numbers are 16-bit unless precision needs more: scores of attention, statistics of norms, coordinates.
//
// Layer norms before a matrix product are folded into it: with mean m and scale s of a row x,
//     norm(x) W + b = s (x W' - m u) + b',   W' = diag(w) W,  u = w W,  b' = b + v W   (w, v: weight and bias of the norm)
// so that only m and s are needed. The pass that writes x leaves sums and sums of squares for each tile of 32 columns.
#include <metal_stdlib>
#include <metal_tensor>
#include <MetalPerformancePrimitives/MetalPerformancePrimitives.h>
using namespace metal;
using namespace mpp::tensor_ops;

constant int SIDE = 576, PATCH = 16, GRID = 36, WINDOW = 18, WINDOWED = 325, TOKENS = 1300, ROOM = 1312, ROWS = 300, ROWROOM = 304;
// Grids are kept with a border of zeros: a place is one of 38 rows of 37, so that a row's right border is the next row's left
constant int PARTS = 12; // of a row of the backbone, 32 columns each, in the sums for the norms
constant int LINE = 37, PLACES = 1440;
inline int place(int x, int y) { return (y + 1) * LINE + x + 1; }

template <class T, int N, int M> using Flat = tensor<T, extents<int, N, M>, tensor_inline>;      // M rows of N, one after another
using Strided = tensor<device half, dextents<int, 2>, tensor_inline>;
inline Strided strided(device half *at, int n, int m, int step) { return Strided(at, dextents<int, 2>(n, m), array<int, 2>{1, step}); }

// Where the elements of a cooperative tensor are, as macOS 26.6 lays them out in a SIMD group: the lanes share blocks of 16 x 16,
// each with 4 columns in 2 rows of every block, 8 rows apart; blocks go along the columns first. `layout` checks it.
struct Lane { ushort row, column; };
inline Lane lane_of(ushort i) { return {ushort(i / 2 % 4 + i / 16 * 4), ushort(i / 8 % 2 * 8 + i % 2 * 4)}; }
template <int N> inline ushort half_row(ushort k) { return k / (N / 2) * 2 + k / 4 % 2; } // of 8 rows each; k is known when compiled
template <int N> inline ushort2 at_of(Lane l, ushort k) { return ushort2(l.column + k % 4 + k % (N / 2) / 8 * 16, l.row + half_row<N>(k) * 8); }

#define KERNEL(name, ...) template [[host_name(#name)]] [[kernel]] decltype(__VA_ARGS__) __VA_ARGS__;
#define EACH(t, k) _Pragma("clang loop unroll(full)") for (ushort k = 0; k < t.get_capacity(); k++)
// Four registers in a row hold four columns in a row
#define FOURS(t, k) _Pragma("clang loop unroll(full)") for (ushort k = 0; k < t.get_capacity(); k += 4)
#define GET(t, k) float4(t[k], t[k + 1], t[k + 2], t[k + 3])
#define PUT(t, k, v) { t[k] = (v).x, t[k + 1] = (v).y, t[k + 2] = (v).z, t[k + 3] = (v).w; }
inline float4 load(device const half *p) { return float4(*(device const half4 *)p); }
// Pairs of four columns: the first numbers, then the second ones
struct Pairs { float4 x, y; };
inline Pairs pairs(device const float2 *p) { float4 a = *(device const float4 *)p, b = *(device const float4 *)(p + 2); return {float4(a.xz, b.xz), float4(a.yw, b.yw)}; }
inline void save(device half *p, float4 v) { *(device half4 *)p = half4(v); }
inline float4 load(threadgroup const half *p) { return float4(*(threadgroup const half4 *)p); }
inline void save(threadgroup half *p, float4 v) { *(threadgroup half4 *)p = half4(v); }
constant float LOW = -1e30f; // fast arithmetic may take infinity for impossible
constexpr constant auto SUM = matmul2d_descriptor::mode::multiply_accumulate;

template <class F> inline F gelu(F x) {
    // Error function, Abramowitz and Stegun 7.1.26: off by 1.5e-7 at most
    F a = abs(x) * M_SQRT1_2_F, t = 1 / (1 + 0.3275911f * a);
    F e = ((((1.061405429f * t - 1.453152027f) * t + 1.421413741f) * t - 0.284496736f) * t + 0.254829592f) * t * exp(-a * a);
    return max(x, 0.0f) - 0.5f * abs(x) * e;
}

// ---- The backbone

kernel void patches(device const float *photo [[buffer(0)]], device half *weights [[buffer(1)]], device half *table [[buffer(2)]],
                    device half *out [[buffer(3)]], device float2 *stats [[buffer(4)]], threadgroup half *cut [[threadgroup(0)]],
                    uint2 g [[threadgroup_position_in_grid]], uint i [[thread_index_in_threadgroup]], uint li [[thread_index_in_simdgroup]]) {
    Lane lane = lane_of(li);
    constexpr int M = 16; // six SIMD groups with 64 columns each
    for (int m = i / 32; m < M; m += 6) {
        int t = g.y * M + m, w = t / WINDOWED, k = t % WINDOWED - 1;
        bool real = k >= 0 && t < TOKENS;
        int x = (w % 2 * WINDOW + k % WINDOW) * PATCH, y = (w / 2 * WINDOW + k / WINDOW) * PATCH;
        for (int c = i % 32; c < 768; c += 32)
            cut[m * 768 + c] = real ? half(photo[(c / 256) * SIDE * SIDE + (y + c % 256 / PATCH) * SIDE + x + c % PATCH]) : 0;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    int n = i / 32;
    {
        constexpr auto desc = matmul2d_descriptor(M, 64, 768);
        matmul2d<desc, execution_simdgroup> op;
        Flat<threadgroup half, 768, M> A(cut, extents<int, 768, M>());
        Flat<device half, 64, 768> W(weights + n * 64 * 768, extents<int, 64, 768>());
        auto y = op.get_destination_cooperative_tensor<decltype(A), decltype(W), float>();
        decltype(y) squares;
        op.run(A, W, y);
        FOURS(y, k) {
            auto at = at_of<64>(lane, k);
            int c = (g.y * M + at[1]) * 384 + n * 64 + at[0];
            float4 v = GET(y, k) + load(table + c);
            save(out + c, v);
            PUT(y, k, v);
            PUT(squares, k, v * v);
        }
        auto a = op.get_row_reduction_destination_cooperative_tensor<decltype(A), decltype(W), float>();
        decltype(a) b;
        reduce_rows(y, a), reduce_rows(squares, b);
        EACH(a, k) {
            device float2 *to = stats + (g.y * M + (lane.row + k * 8)) * PARTS + n * 2;
            to[0] = float2(a[k], b[k]), to[1] = 0;
        }
    }
}

// Mean and scale of a row from the sums of its tiles
inline float2 spread(device const float2 *stats, int parts, int width, float eps) {
    float2 s = 0;
    for (int k = 0; k < parts; k++) s += stats[k];
    s /= width;
    return float2(s.x, rsqrt(max(s.y - s.x * s.x, 0.0f) + eps));
}

// Norm, product, bias, perhaps GELU. Two or four tiles side by side in a threadgroup, of
// 32 columns, take 5 to 10% less time than single ones of 64.
template <int M, int N, int SIDE_BY_SIDE, bool ACT, bool HEADS>
[[kernel]] void enter(device half *x [[buffer(0)]], device const float2 *stats [[buffer(1)]], device half *weights [[buffer(2)]],
                      device const float2 *bias [[buffer(3)]], device half *out [[buffer(4)]], uint2 place [[threadgroup_position_in_grid]],
                      uint sg [[simdgroup_index_in_threadgroup]], uint li [[thread_index_in_simdgroup]]) {
    Lane lane = lane_of(li);
    const uint2 g = uint2(place.x * SIDE_BY_SIDE + sg, place.y);
    constexpr auto desc = matmul2d_descriptor(M, N, 384);
    matmul2d<desc, execution_simdgroup> op;
    Flat<device half, 384, M> A(x + g.y * M * 384, extents<int, 384, M>());
    Flat<device half, N, 384> W(weights + g.x * N * 384, extents<int, N, 384>());
    auto y = op.template get_destination_cooperative_tensor<decltype(A), decltype(W), float>();
    auto rows = op.template get_row_reduction_destination_cooperative_tensor<decltype(A), decltype(W), float>();
    op.run(A, W, y);
    float2 s[M / 8];
    EACH(rows, k) s[k] = spread(stats + (g.y * M + (lane.row + k * 8)) * PARTS, PARTS, 384, 1e-6f);
    auto z = op.template get_destination_cooperative_tensor<decltype(A), decltype(W), half>();
    FOURS(y, k) {
        auto at = at_of<N>(lane, k);
        float2 r = s[half_row<N>(k)];
        Pairs b = pairs(bias + g.x * N + at[0]);
        float4 v = r.y * (GET(y, k) - r.x * b.x) + b.y;
        half4 w = half4(ACT ? gelu(v) : v);
        PUT(z, k, w);
    }
    if (HEADS) { auto C = strided(out + (g.x * N / 64 * ROOM + g.y * M) * 64 + g.x * N % 64, N, M, 64); z.store(C); }
    else { auto C = strided(out + g.y * M * 1536 + g.x * N, N, M, 1536); z.store(C); }
}
KERNEL(project, enter<32, 32, 2, false, true>)
KERNEL(widen, enter<32, 32, 4, true, false>)

// x += a W + b, and the statistics of the new x
template <int M, int N, int K>
[[kernel]] void leave(device half *a [[buffer(0)]], device half *weights [[buffer(1)]], device half *bias [[buffer(2)]],
                      device half *x [[buffer(3)]], device half *out [[buffer(4)]], device float2 *stats [[buffer(5)]],
                      uint2 place [[threadgroup_position_in_grid]], uint sg [[simdgroup_index_in_threadgroup]], uint li [[thread_index_in_simdgroup]]) {
    Lane lane = lane_of(li);
    const uint2 g = uint2(place.x * 2 + sg, place.y);
    constexpr auto desc = matmul2d_descriptor(M, N, K);
    matmul2d<desc, execution_simdgroup> op;
    Flat<device half, K, M> A(a + g.y * M * K, extents<int, K, M>());
    Flat<device half, N, K> W(weights + g.x * N * K, extents<int, N, K>());
    auto y = op.template get_destination_cooperative_tensor<decltype(A), decltype(W), float>();
    decltype(y) squares;
    op.run(A, W, y);
    FOURS(y, k) {
        auto at = at_of<N>(lane, k);
        int c = g.x * N + at[0], i = (g.y * M + at[1]) * 384 + c;
        float4 v = GET(y, k) + load(bias + c) + load(x + i);
        save(out + i, v);
        PUT(y, k, v);
        PUT(squares, k, v * v);
    }
    auto p = op.template get_row_reduction_destination_cooperative_tensor<decltype(A), decltype(W), float>();
    decltype(p) q;
    reduce_rows(y, p), reduce_rows(squares, q);
    EACH(p, k) stats[(g.y * M + (lane.row + k * 8)) * PARTS + g.x] = float2(p[k], q[k]);
}
KERNEL(join, leave<16, 32, 384>)
KERNEL(narrow, leave<16, 32, 1536>)
KERNEL(join_batch, leave<32, 32, 384>) // when passes of several photos overlap, larger tiles are better
KERNEL(narrow_batch, leave<32, 32, 1536>)

// Adds a chunk of C keys to the softmax-weighted sum: `top`, `sum` and `acc` are of the keys so far, relative to exp(top)
template <int M, int D, int C, class Queries, class Acc, class Row>
inline void chunk(Lane lane, thread Queries &Q, device half *k, device half *v, int last, thread Row &top, thread Row &sum, thread Acc &acc) {
    constexpr auto scores = matmul2d_descriptor(M, C, D, false, true);
    constexpr auto mix = matmul2d_descriptor(M, D, C, false, false, false, SUM);
    matmul2d<scores, execution_simdgroup> one;
    matmul2d<mix, execution_simdgroup> two;
    Flat<device half, D, C> K(k, extents<int, D, C>()), V(v, extents<int, D, C>());
    auto s = one.template get_destination_cooperative_tensor<decltype(Q), decltype(K), float>();
    one.run(Q, K, s);
    // Not `if (...) s[i] = LOW`: with 16 keys the compiler of macOS 26.6.2 makes wrong numbers of that (LOG.md, 51)
    if (last < C) EACH(s, i) s[i] = at_of<C>(lane, i)[0] >= last ? LOW : s[i];
    auto high = one.template get_row_reduction_destination_cooperative_tensor<decltype(Q), decltype(K), float>();
    decltype(high) part;
    reduce_rows(s, high, reduction_operation::max, float(LOW));
    float f[M / 8], h[M / 8];
    EACH(high, i) { h[i] = max(high[i], top[i]); f[i] = exp(top[i] - h[i]); top[i] = h[i]; }
    auto e = two.template get_left_input_cooperative_tensor<half, half, float>();
    EACH(s, i) { s[i] = exp(s[i] - h[half_row<C>(i)]); e[i] = half(s[i]); }
    reduce_rows(s, part);
    EACH(part, i) sum[i] = sum[i] * f[i] + part[i];
    // With many chunks most do not raise a maximum. With few, the test costs more than it saves.
    if (D == 32 || simd_any(f[0] < 1 || f[M / 8 - 1] < 1)) EACH(acc, i) acc[i] *= f[half_row<D>(i)];
    two.run(e, V, acc);
}

// Attention in registers only. The last chunk has TAIL keys, with those past the end masked.
// 16 queries at a time: with 32, the registers of a thread are over full and fewer SIMD groups share a core.
// Threadgroups: 16 queries for each SIMD group, head, window. Two side by side with the same keys take a sixth less time in
// the windows than one.
template <int T, int D, int TAIL, int SPACE>
[[kernel]] void attend(device half *qkv [[buffer(0)]], device half *out [[buffer(1)]], constant int &heads [[buffer(2)]], uint3 place [[threadgroup_position_in_grid]], uint sg [[simdgroup_index_in_threadgroup]], uint sgs [[simdgroups_per_threadgroup]], uint li [[thread_index_in_simdgroup]]) {
    Lane lane = lane_of(li);
    constexpr int M = 16;
    const uint3 g = uint3(place.x * sgs + sg, place.yz);
    if (g.x * M >= T) return;
    int first = g.z * T, row = first + g.x * M;
    device half *q = qkv + (g.y * SPACE + row) * D, *k = qkv + ((heads + g.y) * SPACE + first) * D, *v = k + heads * SPACE * D;
    constexpr auto mix = matmul2d_descriptor(M, D, 32, false, false, false, SUM);
    matmul2d<mix, execution_simdgroup> op;
    using Any = Flat<device half, D, 32>;
    auto acc = op.template get_destination_cooperative_tensor<Any, Any, float>();
    EACH(acc, i) acc[i] = 0;
    auto rows = op.template get_row_reduction_destination_cooperative_tensor<Any, Any, float>();
    float top[M / 8], sum[M / 8];
    EACH(rows, i) top[i] = LOW, sum[i] = 0;
    constexpr auto scores = matmul2d_descriptor(M, 32, D, false, true);
    matmul2d<scores, execution_simdgroup> one;
    auto Q = one.template get_left_input_cooperative_tensor<half, half, float>();
    Flat<device half, D, M> from(q, extents<int, D, M>());
    Q.load(from);
    int t = 0;
    if (D == 32) for (; t + 64 <= T; t += 64) chunk<M, D, 64>(lane, Q, k + t * D, v + t * D, 64, top, sum, acc);
    for (; t + 32 <= T; t += 32) chunk<M, D, 32>(lane, Q, k + t * D, v + t * D, 32, top, sum, acc);
    chunk<M, D, TAIL>(lane, Q, k + t * D, v + t * D, T - t, top, sum, acc);
    EACH(rows, i) sum[i] = 1 / sum[i];
    FOURS(acc, i) {
        auto at = at_of<D>(lane, i);
        if (g.x * M + at[1] < T) save(out + (row + at[1]) * heads * D + g.y * D + at[0], GET(acc, i) * sum[half_row<D>(i)]);
    }
}
KERNEL(window, attend<WINDOWED, 64, 16, ROOM>)
KERNEL(world, attend<TOKENS, 64, 32, ROOM>)
KERNEL(queries, attend<ROWS, 32, 16, ROWROOM>)

// ---- The projector, on grids with a border. In each threadgroup SIMD groups with 32 columns each share some rows: with 64
// there are too few tiles to keep the matrix hardware busy.

// Norm over the columns that the SIMD groups of a threadgroup hold in `y`, times w, plus b, perhaps SiLU
template <int N, class A, class B, class Op, class Y>
inline void norm(Lane lane, thread Op &op, thread Y &y, device const float2 *wb, int column, int width, float eps, bool silu, threadgroup float2 *shared, uint sg, uint sgs, int M) {
    auto p = op.template get_row_reduction_destination_cooperative_tensor<A, B, float>();
    decltype(p) q;
    Y squares;
    EACH(y, k) squares[k] = y[k] * y[k];
    reduce_rows(y, p), reduce_rows(squares, q);
    EACH(p, k) shared[sg * M + (lane.row + k * 8)] = float2(p[k], q[k]);
    threadgroup_barrier(mem_flags::mem_threadgroup);
    float2 r[4];
    EACH(p, k) {
        float2 s = 0;
        for (uint j = 0; j < sgs; j++) s += shared[j * M + (lane.row + k * 8)];
        s /= width;
        r[k] = float2(s.x, rsqrt(max(s.y - s.x * s.x, 0.0f) + eps));
    }
    FOURS(y, k) {
        auto at = at_of<N>(lane, k);
        float2 s = r[half_row<N>(k)];
        Pairs c = pairs(wb + column + at[0]);
        float4 v = (GET(y, k) - s.x) * s.y * c.x + c.y;
        if (silu) v /= 1 + exp(-v);
        PUT(y, k, v);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
}

// The four features, each with its norm folded in, to 256 channels, from windows to two grids of 128 channels
template <int M>
[[kernel]] void gathered(device half *x0 [[buffer(0)]], device half *x1 [[buffer(1)]], device half *x2 [[buffer(2)]], device half *x3 [[buffer(3)]],
                   device const float2 *stats [[buffer(4)]], device half *weights [[buffer(5)]], device const float2 *bias [[buffer(6)]],
                   device const float2 *wb [[buffer(7)]], device half *out [[buffer(8)]], threadgroup float2 *shared [[threadgroup(0)]],
                   uint g [[threadgroup_position_in_grid]], uint sg [[simdgroup_index_in_threadgroup]], uint li [[thread_index_in_simdgroup]]) {
    Lane lane = lane_of(li);
    constexpr int N = 32;
    constexpr auto desc = matmul2d_descriptor(M, N, 384);
    using A = Flat<device half, 384, M>;
    using B = Flat<device half, N, 384>;
    matmul2d<desc, execution_simdgroup> op;
    auto y = op.template get_destination_cooperative_tensor<A, B, float>();
    EACH(y, k) y[k] = 0;
    for (int f = 0; f < 4; f++) {
        device half *x = f == 0 ? x0 : f == 1 ? x1 : f == 2 ? x2 : x3;
        A a(x + g * M * 384, extents<int, 384, M>());
        B b(weights + (f * 8 + sg) * N * 384, extents<int, N, 384>());
        auto z = op.template get_destination_cooperative_tensor<A, B, float>();
        op.run(a, b, z);
        auto rows = op.template get_row_reduction_destination_cooperative_tensor<A, B, float>();
        float2 s[M / 8];
        EACH(rows, k) s[k] = spread(stats + (f * ROOM + g * M + (lane.row + k * 8)) * PARTS, PARTS, 384, 1e-6f);
        EACH(z, k) {
            auto at = at_of<N>(lane, k);
            float2 c = bias[f * 256 + sg * N + at[0]], r = s[half_row<N>(k)];
            y[k] += r.y * (z[k] - r.x * c.x) + c.y;
        }
    }
    norm<N, A, B>(lane, op, y, wb, sg * N, 256, 1e-6f, true, shared, sg, 8, M);
    FOURS(y, k) {
        auto at = at_of<N>(lane, k);
        int t = g * M + at[1], w = t / WINDOWED, p = t % WINDOWED - 1;
        if (p >= 0 && t < TOKENS) save(out + place(w % 2 * WINDOW + p % WINDOW, w / 2 * WINDOW + p / WINDOW) * 128 + sg % 4 * N + at[0] + sg / 4 * PLACES * 128, GET(y, k));
    }
}
KERNEL(gather, gathered<16>)
KERNEL(gather_batch, gathered<32>)

inline bool inside(int k) { return k < GRID * LINE && k % LINE < GRID; } // k counts from the first place

// 3 x 3 convolution of 128 channels, norm, SiLU. The three neighbours in a line lie one after another in memory, so a line
// is one product with 384 inputs, whose rows overlap
kernel void convolve(device half *in [[buffer(0)]], device half *weights [[buffer(1)]], device const float2 *wb [[buffer(2)]],
                     device half *out [[buffer(3)]], threadgroup float2 *shared [[threadgroup(0)]],
                     uint g [[threadgroup_position_in_grid]], uint sg [[simdgroup_index_in_threadgroup]], uint li [[thread_index_in_simdgroup]]) {
    Lane lane = lane_of(li);
    constexpr int M = 16, N = 16; // more and smaller SIMD groups: one alone gets a ninth of a core's matrix rate
    constexpr auto desc = matmul2d_descriptor(M, N, 384, false, false, false, SUM);
    using A = Strided;
    using B = Flat<device half, N, 384>;
    matmul2d<desc, execution_simdgroup> op;
    auto y = op.get_destination_cooperative_tensor<A, B, float>();
    EACH(y, k) y[k] = 0;
    int first = place(0, 0) + g * M;
    for (int s = 0; s < 3; s++) {
        A a = strided(in + (first + (s - 1) * LINE - 1) * 128, 384, M, 128);
        B b(weights + (sg * 3 + s) * N * 384, extents<int, N, 384>());
        op.run(a, b, y);
    }
    norm<N, A, B>(lane, op, y, wb, sg * N, 128, 1e-6f, true, shared, sg, 8, M);
    FOURS(y, k) {
        auto at = at_of<N>(lane, k);
        if (inside(g * M + at[1])) save(out + (first + at[1]) * 128 + sg * N + at[0], GET(y, k));
    }
}

// The five parts to 256 channels, with two norms: the features that the decoder looks at
template <int M>
[[kernel]] void fused(device half *x0 [[buffer(0)]], device half *x1 [[buffer(1)]], device half *x2 [[buffer(2)]], device half *x3 [[buffer(3)]],
                 device half *weights [[buffer(4)]], device const float2 *wb [[buffer(5)]], device half *out [[buffer(6)]],
                 threadgroup float2 *shared [[threadgroup(0)]], uint g [[threadgroup_position_in_grid]], uint sg [[simdgroup_index_in_threadgroup]], uint li [[thread_index_in_simdgroup]]) {
    Lane lane = lane_of(li);
    constexpr int N = 32;
    constexpr auto desc = matmul2d_descriptor(M, N, 128, false, false, false, SUM);
    using A = Strided;
    using B = Flat<device half, N, 128>;
    matmul2d<desc, execution_simdgroup> op;
    auto y = op.template get_destination_cooperative_tensor<A, B, float>();
    EACH(y, k) y[k] = 0;
    int first = place(0, 0) + g * M;
    for (int s = 0; s < 5; s++) {
        A a = strided((s < 2 ? x0 + s * PLACES * 128 : s == 2 ? x1 : s == 3 ? x2 : x3) + first * 128, 128, M, 128);
        B b(weights + (sg * 5 + s) * N * 128, extents<int, N, 128>());
        op.run(a, b, y);
    }
    norm<N, A, B>(lane, op, y, wb, sg * N, 256, 1e-6f, true, shared, sg, 8, M);
    norm<N, A, B>(lane, op, y, wb + 256, sg * N, 256, 1e-6f, false, shared, sg, 8, M);
    FOURS(y, k) {
        auto at = at_of<N>(lane, k);
        if (inside(g * M + at[1])) save(out + (first + at[1]) * 256 + sg * N + at[0], GET(y, k));
    }
}
KERNEL(fuse, fused<16>)
KERNEL(fuse_batch, fused<32>)

// ---- The 300 queries

// Values for the deformable attention of one decoder layer
kernel void values(device half *memory [[buffer(0)]], device half *weights [[buffer(1)]], device half *bias [[buffer(2)]],
                   device half *out [[buffer(3)]], uint2 group [[threadgroup_position_in_grid]], uint sg [[simdgroup_index_in_threadgroup]], uint li [[thread_index_in_simdgroup]]) {
    Lane lane = lane_of(li);
    const uint2 g = uint2(group.x * 2 + sg, group.y);
    constexpr int M = 32, N = 32;
    constexpr auto desc = matmul2d_descriptor(M, N, 256);
    matmul2d<desc, execution_simdgroup> op;
    int first = place(0, 0) + g.y * M;
    Flat<device half, 256, M> A(memory + first * 256, extents<int, 256, M>());
    Flat<device half, N, 256> W(weights + g.x * N * 256, extents<int, N, 256>());
    auto y = op.get_destination_cooperative_tensor<decltype(A), decltype(W), float>();
    op.run(A, W, y);
    FOURS(y, k) {
        auto at = at_of<N>(lane, k);
        if (inside(g.y * M + at[1])) save(out + (first + at[1]) * 256 + g.x * N + at[0], GET(y, k) + load(bias + g.x * N + at[0]));
    }
}

// Linear layer and norm of the places, for the score and the box
kernel void encode(device half *memory [[buffer(0)]], device half *weights [[buffer(1)]], device const float *bias [[buffer(2)]],
                   device const float2 *wb [[buffer(3)]], device half *out [[buffer(4)]], threadgroup float2 *shared [[threadgroup(0)]],
                   uint g [[threadgroup_position_in_grid]], uint sg [[simdgroup_index_in_threadgroup]], uint li [[thread_index_in_simdgroup]]) {
    Lane lane = lane_of(li);
    constexpr int M = 16, N = 64;
    constexpr auto desc = matmul2d_descriptor(M, N, 256);
    using A = Flat<device half, 256, M>;
    using B = Flat<device half, N, 256>;
    matmul2d<desc, execution_simdgroup> op;
    int first = place(0, 0) + g * M;
    A a(memory + first * 256, extents<int, 256, M>());
    B b(weights + sg * N * 256, extents<int, N, 256>());
    auto y = op.get_destination_cooperative_tensor<A, B, float>();
    op.run(a, b, y);
    EACH(y, k) y[k] += bias[sg * N + at_of<N>(lane, k)[0]];
    norm<N, A, B>(lane, op, y, wb, sg * N, 256, 1e-5f, false, shared, sg, 4, M);
    Strided C = strided(out + g * M * 256 + sg * N, N, M, 256);
    auto z = op.get_destination_cooperative_tensor<A, B, half>();
    EACH(y, k) z[k] = half(y[k]);
    z.store(C);
}

// The best of the four scores of each place
kernel void score(device half *e [[buffer(0)]], device const float4 *weights [[buffer(1)]], device const float4 &bias [[buffer(2)]],
                  device float *out [[buffer(3)]], uint2 at [[thread_position_in_grid]], uint i [[thread_index_in_simdgroup]]) {
    int m = at.y;
    float4 s = 0;
    for (int c = i; c < 256; c += 32) s += e[m * 256 + c] * weights[c];
    s = simd_sum(s) + bias;
    if (i == 0) out[m] = inside(m) ? max(max(s.x, s.y), max(s.z, s.w)) : LOW;
}

// Places of the 300 best scores, best first
kernel void choose(device const float *scores [[buffer(0)]], device int *out [[buffer(1)]], uint2 at [[thread_position_in_grid]], uint i [[thread_index_in_simdgroup]]) {
    int m = at.y;
    if (!inside(m)) return;
    float mine = scores[m];
    int rank = 0;
    for (int k = i; k < GRID * LINE; k += 32) rank += scores[k] > mine || (scores[k] == mine && k < m);
    rank = simd_sum(rank);
    if (i == 0 && rank < ROWS) out[rank] = m;
}

// Linear layer of 16 rows in threadgroup memory; each SIMD group does the columns N * sg and on. Bias as float.
template <int K, int N, bool RELU, class To>
inline void linear(Lane lane, threadgroup half *a, device half *weights, device const float *bias, threadgroup To *out, int width, uint sg) {
    constexpr int M = 16;
    constexpr auto desc = matmul2d_descriptor(M, N, K);
    matmul2d<desc, execution_simdgroup> op;
    Flat<threadgroup half, K, M> A(a, extents<int, K, M>());
    Flat<device half, N, K> W(weights + sg * N * K, extents<int, N, K>());
    auto y = op.template get_destination_cooperative_tensor<decltype(A), decltype(W), float>();
    op.run(A, W, y);
    if (N % 16) EACH(y, k) { // eight columns do not fill a block
        if (!y.is_valid_element(k)) continue;
        auto at = y.get_multidimensional_index(k);
        float v = y[k] + bias[sg * N + at[0]];
        out[at[1] * width + sg * N + at[0]] = To(RELU ? max(v, 0.0f) : v);
    } else FOURS(y, k) {
        auto at = at_of<N>(lane, k);
        float4 v = GET(y, k) + *(device const float4 *)(bias + sg * N + at[0]);
        *(threadgroup vec<To, 4> *)(out + at[1] * width + sg * N + at[0]) = vec<To, 4>(RELU ? max(v, 0.0f) : v);
    }
}

// Everything between the choice and the decoder, 16 queries at a time: box, waves, position
kernel void refer(device half *e [[buffer(0)]], device const int *chosen [[buffer(1)]], device half *weights [[buffer(2)]], device const float *bias [[buffer(3)]],
                  device const float4 *learned [[buffer(4)]], device const float *divisors [[buffer(5)]], device half *queries [[buffer(6)]],
                  device float4 *boxes [[buffer(7)]], device half *position [[buffer(8)]], device half *both [[buffer(9)]],
                  threadgroup half *one [[threadgroup(0)]], threadgroup half *two [[threadgroup(1)]], threadgroup float *out [[threadgroup(2)]],
                  uint g [[threadgroup_position_in_grid]], uint sg [[simdgroup_index_in_threadgroup]], uint i [[thread_index_in_threadgroup]], uint li [[thread_index_in_simdgroup]]) {
    Lane lane = lane_of(li);
    constexpr int M = 16;
    for (int k = i; k < M * 256; k += 256) { int r = g * M + k / 256; one[k] = r < ROWS ? e[chosen[r] * 256 + k % 256] : 0; }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    linear<256, 32, true>(lane, one, weights, bias, two, 256, sg);
    threadgroup_barrier(mem_flags::mem_threadgroup);
    linear<256, 32, true>(lane, two, weights + 65536, bias + 256, one, 256, sg);
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (sg == 0) linear<256, 8, false>(lane, one, weights + 131072, bias + 512, out, 8, 0); // four of the eight are needed
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (i < M && g * M + i < uint(ROWS)) {
        int r = g * M + i, p = chosen[r];
        float4 d = ((threadgroup float4 *)out)[i * 2], l = learned[r];
        float2 centre = (float2(p % LINE, p / LINE) + 0.5f) / GRID, xy = d.xy * 0.05f + centre, wh = exp(d.zw) * 0.05f;
        float4 b = float4(l.xy * wh + xy, exp(l.zw) * wh);
        boxes[r] = b;
        ((threadgroup float4 *)out)[i * 2] = b;
    } else if (i < M) ((threadgroup float4 *)out)[i * 2] = 0;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    for (int k = i; k < M * 512; k += 256) {
        int part = k % 512 / 128, j = k % 128;
        float x = out[k / 512 * 8 + (part == 0 ? 1 : part == 1 ? 0 : part)] * 6.2831854820251465f / divisors[j];
        one[k] = half(j % 2 ? cos(x) : sin(x));
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    linear<512, 32, true>(lane, one, weights + 133120, bias + 520, two, 256, sg);
    threadgroup_barrier(mem_flags::mem_threadgroup);
    linear<256, 32, false>(lane, two, weights + 264192, bias + 776, one, 256, sg);
    threadgroup_barrier(mem_flags::mem_threadgroup);
    for (int k = i; k < M * 256; k += 256) {
        int at = g * M * 256 + k;
        position[at] = one[k];
        both[at] = one[k] + queries[at];
    }
}

// ---- The decoder

// y = a W + b, 300 rows to a head's worth of columns; perhaps with ReLU, or per head as `attend` wants it
template <int N, bool RELU, bool HEADS, int WIDTH>
[[kernel]] void dense(device half *a [[buffer(0)]], device half *weights [[buffer(1)]], device const float *bias [[buffer(2)]],
                      device half *out [[buffer(3)]], uint2 place [[threadgroup_position_in_grid]], uint sg [[simdgroup_index_in_threadgroup]], uint sgs [[simdgroups_per_threadgroup]], uint li [[thread_index_in_simdgroup]]) {
    Lane lane = lane_of(li);
    const uint2 g = uint2(place.x * sgs + sg, place.y);
    constexpr int M = 16;
    constexpr auto desc = matmul2d_descriptor(M, N, 256);
    matmul2d<desc, execution_simdgroup> op;
    Flat<device half, 256, M> A(a + g.y * M * 256, extents<int, 256, M>());
    Flat<device half, N, 256> W(weights + g.x * N * 256, extents<int, N, 256>());
    auto y = op.template get_destination_cooperative_tensor<decltype(A), decltype(W), float>();
    op.run(A, W, y);
    FOURS(y, k) {
        auto at = at_of<N>(lane, k);
        float4 v = GET(y, k) + *(device const float4 *)(bias + g.x * N + at[0]);
        save(out + (HEADS ? (g.x * ROWROOM + g.y * M + at[1]) * N + at[0] : (g.y * M + at[1]) * WIDTH + g.x * N + at[0]), RELU ? max(v, 0.0f) : v);
    }
}
KERNEL(dense_heads, dense<32, false, true, 0>)
KERNEL(dense_relu, dense<32, true, false, 2048>)


// out = norm(x + a W + bias), and perhaps both = out + position, for 16 rows of 256 in 8 SIMD groups
template <bool BOTH, class In, class Rest, class Out>
inline void residual(Lane lane, In a, device half *weights, device const float *bias, device const float2 *wb, Rest x, Out out,
                     device const half *position, threadgroup half *both, threadgroup float2 *shared, uint sg) {
    constexpr int M = 16, N = 32;
    constexpr auto desc = matmul2d_descriptor(M, N, 256);
    using A = Flat<metal::remove_pointer_t<In>, 256, M>;
    using B = Flat<device half, N, 256>;
    matmul2d<desc, execution_simdgroup> op;
    A left(a, extents<int, 256, M>());
    B right(weights + sg * N * 256, extents<int, N, 256>());
    auto y = op.template get_destination_cooperative_tensor<A, B, float>();
    op.run(left, right, y);
    FOURS(y, k) {
        auto at = at_of<N>(lane, k);
        int c = sg * N + at[0];
        float4 v = GET(y, k) + *(device const float4 *)(bias + c) + load(x + at[1] * 256 + c);
        PUT(y, k, v);
    }
    norm<N, A, B>(lane, op, y, wb, sg * N, 256, 1e-5f, false, shared, sg, 8, M);
    FOURS(y, k) {
        auto at = at_of<N>(lane, k);
        int i = at[1] * 256 + sg * N + at[0];
        save(out + i, GET(y, k));
        if (BOTH) save(both + i, GET(y, k) + load(position + i));
    }
}
// What follows self-attention: its product and norm, the look at the photo, the product and norm of that
kernel void cross(device half *a [[buffer(0)]], device half *x [[buffer(1)]], device const half *position [[buffer(2)]],
                  device half *w1 [[buffer(3)]], device const float *b1 [[buffer(4)]], device const float2 *wb1 [[buffer(5)]],
                  device half *w2 [[buffer(6)]], device const float *b2 [[buffer(7)]], device const float4 *boxes [[buffer(8)]], device half *values [[buffer(9)]],
                  device half *w3 [[buffer(10)]], device const float *b3 [[buffer(11)]], device const float2 *wb3 [[buffer(12)]], device half *out [[buffer(13)]],
                  threadgroup float2 *shared [[threadgroup(0)]], threadgroup half *now [[threadgroup(1)]], threadgroup half *both [[threadgroup(2)]], threadgroup float *where [[threadgroup(3)]],
                  uint g [[threadgroup_position_in_grid]], uint sg [[simdgroup_index_in_threadgroup]], uint i [[thread_index_in_threadgroup]], uint li [[thread_index_in_simdgroup]]) {
    Lane lane = lane_of(li);
    constexpr int M = 16, N = 32; // 64 offsets and 32 scores
    const int first = g * M * 256;
    residual<true>(lane, a + first, w1, b1, wb1, x + first, now, position + first, both, shared, sg);
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (sg < 3) {
        constexpr auto desc = matmul2d_descriptor(M, N, 256);
        matmul2d<desc, execution_simdgroup> op;
        Flat<threadgroup half, 256, M> A(both, extents<int, 256, M>());
        Flat<device half, N, 256> W(w2 + sg * N * 256, extents<int, N, 256>());
        auto y = op.get_destination_cooperative_tensor<decltype(A), decltype(W), float>();
        op.run(A, W, y);
        EACH(y, k) { auto at = at_of<N>(lane, k); where[at[1] * 96 + sg * N + at[0]] = y[k] + b2[sg * N + at[0]]; }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    // A thread does one head of one query, and its result takes the place of `both`
    const int r = i / 16, head = i % 16;
    if (g * M + r < uint(ROWS)) {
        threadgroup const float2 *offsets = (threadgroup const float2 *)(where + r * 96) + head * 2;
        float2 s = ((threadgroup const float2 *)(where + r * 96 + 64))[head];
        s = exp(s - max(s.x, s.y));
        s /= s.x + s.y;
        float4 b = boxes[g * M + r];
        float4 sum[4] = {0, 0, 0, 0};
        for (int p = 0; p < 2; p++) {
            float2 at = (b.xy + offsets[p] * b.zw * 0.25f) * GRID - 0.5f, low = floor(at), f = at - low;
            for (int j = 0; j < 4; j++) {
                float2 c = low + float2(j & 1, j >> 1);
                if (any(c < 0) || any(c >= GRID)) continue;
                float w = s[p] * (j & 1 ? f.x : 1 - f.x) * (j >> 1 ? f.y : 1 - f.y);
                device const half4 *v = (device const half4 *)(values + place(c.x, c.y) * 256 + head * 16);
                for (int c = 0; c < 4; c++) sum[c] += w * float4(v[c]);
            }
        }
        threadgroup half4 *to = (threadgroup half4 *)(both + r * 256 + head * 16);
        for (int c = 0; c < 4; c++) to[c] = half4(sum[c]);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    residual<false>(lane, both, w3, b3, wb3, now, out + first, position, both, shared, sg);
}

// The same in two passes, for wide inputs: tiles of x + a W + b that need not wait for each other, then the norm by row.
// One SIMD group alone gets a sixth of a core's matrix rate, so SHARE of them do a part of the inner dimension each.
constant int SHARE = 4;
kernel void shrink(device half *a [[buffer(0)]], device half *weights [[buffer(1)]], device const float *bias [[buffer(2)]], device half *x [[buffer(3)]],
                   device half *out [[buffer(4)]], threadgroup float *parts [[threadgroup(0)]], uint2 g [[threadgroup_position_in_grid]],
                   uint sg [[simdgroup_index_in_threadgroup]], uint li [[thread_index_in_simdgroup]]) {
    constexpr int M = 16, N = 32, K = 2048 / SHARE;
    constexpr auto desc = matmul2d_descriptor(M, N, K);
    using B = Flat<device half, N, K>;
    matmul2d<desc, execution_simdgroup> op;
    Strided left = strided(a + g.y * M * 2048 + sg * K, K, M, 2048);
    B right(weights + (g.x * 2048 + sg * K) * N, extents<int, N, K>());
    auto y = op.get_destination_cooperative_tensor<Strided, B, float>();
    op.run(left, right, y);
    EACH(y, k) parts[(sg * 16 + k) * 32 + li] = y[k]; // in the order of the registers
    threadgroup_barrier(mem_flags::mem_threadgroup);
    Lane lane = lane_of(li);
    // and each adds up a part of the 16 registers: four columns
    auto at = at_of<N>(lane, sg * 4);
    int to = (g.y * M + at[1]) * 256 + g.x * N + at[0];
    float4 v = load(x + to) + *(device const float4 *)(bias + g.x * N + at[0]);
    for (int p = 0; p < SHARE; p++) for (int k = 0; k < 4; k++) v[k] += parts[(p * 16 + sg * 4 + k) * 32 + li];
    save(out + to, v);
}
// In batches there are enough tiles under way without sharing. The parts are added in the same order, for the same answers.
kernel void shrink_batch(device half *a [[buffer(0)]], device half *weights [[buffer(1)]], device const float *bias [[buffer(2)]], device half *x [[buffer(3)]],
                         device half *out [[buffer(4)]], uint2 p [[threadgroup_position_in_grid]], uint sgs [[simdgroups_per_threadgroup]],
                         uint sg [[simdgroup_index_in_threadgroup]], uint li [[thread_index_in_simdgroup]]) {
    constexpr int M = 16, N = 32, K = 2048 / SHARE;
    const uint2 g(p.x * sgs + sg, p.y);
    constexpr auto desc = matmul2d_descriptor(M, N, K);
    using B = Flat<device half, N, K>;
    matmul2d<desc, execution_simdgroup> op;
    auto y = op.get_destination_cooperative_tensor<Strided, B, float>();
    Lane lane = lane_of(li);
    float4 v[M * N / 128];
    FOURS(y, k) {
        auto at = at_of<N>(lane, k);
        v[k / 4] = load(x + (g.y * M + at[1]) * 256 + g.x * N + at[0]) + *(device const float4 *)(bias + g.x * N + at[0]);
    }
    for (int s = 0; s < SHARE; s++) {
        Strided left = strided(a + g.y * M * 2048 + s * K, K, M, 2048);
        B right(weights + (g.x * 2048 + s * K) * N, extents<int, N, K>());
        op.run(left, right, y);
        FOURS(y, k) v[k / 4] += GET(y, k);
    }
    FOURS(y, k) {
        auto at = at_of<N>(lane, k);
        save(out + (g.y * M + at[1]) * 256 + g.x * N + at[0], v[k / 4]);
    }
}
kernel void normal(device half4 *x [[buffer(0)]], device const float2 *wb [[buffer(1)]], device half4 *position [[buffer(2)]],
                   device half4 *out [[buffer(3)]], device half4 *both [[buffer(4)]], uint2 g [[threadgroup_position_in_grid]], uint i [[thread_index_in_threadgroup]]) {
    float4 v[2];
    float2 s = 0;
    for (int k = 0; k < 2; k++) v[k] = float4(x[g.y * 64 + k * 32 + i]), s += float2(dot(v[k], 1), dot(v[k], v[k]));
    s = simd_sum(s) / 256;
    float r = rsqrt(max(s.y - s.x * s.x, 0.0f) + 1e-5f);
    for (int k = 0; k < 2; k++) {
        int c = k * 32 + i, at = g.y * 64 + c;
        device const float2 *p = wb + c * 4;
        float4 y = (v[k] - s.x) * r * float4(p[0].x, p[1].x, p[2].x, p[3].x) + float4(p[0].y, p[1].y, p[2].y, p[3].y);
        out[at] = half4(y), both[at] = half4(y + float4(position[at]));
    }
}

// The last norm and the heads: half of the threadgroups do class and box, the others the direction
kernel void answer(device half *x [[buffer(0)]], device const float2 *wb [[buffer(1)]], device half *weights [[buffer(2)]], device const float *bias [[buffer(3)]],
                   device const float4 *refs [[buffer(4)]], device float4 *boxes [[buffer(5)]], device float4 *logits [[buffer(6)]], device float2 *directions [[buffer(7)]],
                   threadgroup half *zero [[threadgroup(0)]], threadgroup half *one [[threadgroup(1)]], threadgroup half *two [[threadgroup(2)]], threadgroup float *out [[threadgroup(3)]],
                   uint2 at [[threadgroup_position_in_grid]], uint sg [[simdgroup_index_in_threadgroup]], uint i [[thread_index_in_threadgroup]], uint li [[thread_index_in_simdgroup]]) {
    Lane lane = lane_of(li);
    constexpr int M = 16;
    const int g = at.x, h = at.y;
    for (int m = sg; m < M; m += 8) {
        device half *row = x + (g * M + m) * 256;
        float2 s = 0;
        for (int c = li; c < 256; c += 32) { float v = row[c]; s += float2(v, v * v); }
        s = simd_sum(s) / 256;
        float r = rsqrt(max(s.y - s.x * s.x, 0.0f) + 1e-5f);
        for (int c = li; c < 256; c += 32) zero[m * 256 + c] = half((row[c] - s.x) * r * wb[c].x + wb[c].y);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (sg == 0 && h == 0) linear<256, 8, false>(lane, zero, weights + 2 * 133120, bias + 2 * 520, out, 8, 0); // class
    linear<256, 32, true>(lane, zero, weights + h * 133120, bias + h * 520, one, 256, sg);
    threadgroup_barrier(mem_flags::mem_threadgroup);
    linear<256, 32, true>(lane, one, weights + h * 133120 + 65536, bias + h * 520 + 256, two, 256, sg);
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (sg == 0) linear<256, 8, false>(lane, two, weights + h * 133120 + 131072, bias + h * 520 + 512, out + M * 8, 8, 0);
    threadgroup_barrier(mem_flags::mem_threadgroup);
    uint r = g * M + i;
    if (i < M && r < uint(ROWS)) {
        threadgroup const float4 *o = (threadgroup const float4 *)out;
        float4 b = refs[r], d = o[2 * (M + i)];
        if (h == 0) logits[r] = o[2 * i], boxes[r] = float4(d.xy * b.zw + b.xy, exp(d.zw) * b.zw);
        else directions[r] = d.xy;
    }
}

// A plain product, 1312 x 384 by 384 x 1536. Not part of the detector: the profile measures against it
kernel void reference(device half *a [[buffer(0)]], device half *w [[buffer(1)]], device half *c [[buffer(2)]], uint2 g [[threadgroup_position_in_grid]]) {
    constexpr auto desc = matmul2d_descriptor(32, 64, 384);
    matmul2d<desc, execution_simdgroup> op;
    Flat<device half, 384, 32> A(a + g.y * 32 * 384, extents<int, 384, 32>());
    Flat<device half, 64, 384> W(w + g.x * 64 * 384, extents<int, 64, 384>());
    Strided C = strided(c + g.y * 32 * 1536 + g.x * 64, 64, 32, 1536);
    auto y = op.get_destination_cooperative_tensor<decltype(A), decltype(W), half>();
    op.run(A, W, y);
    y.store(C);
}

// Counts, to keep the GPU from going back to sleep. The result goes nowhere: a volatile keeps the loop.
kernel void awake(uint i [[thread_position_in_grid]]) {
    volatile thread uint x = i;
    for (int k = 0; k < 4000; k++) x = x * 1664525u + 1013904223u;
}

// Counts the elements that are not where `at_of` and `half_row` say, for each shape of tile in use
template <int M, int N, int K> inline int misplaced(Lane lane) {
    constexpr auto desc = matmul2d_descriptor(M, N, K);
    matmul2d<desc, execution_simdgroup> op;
    using A = Flat<device half, K, M>;
    using W = Flat<device half, N, K>;
    auto y = op.template get_destination_cooperative_tensor<A, W, float>();
    auto left = op.template get_left_input_cooperative_tensor<half, half, float>();
    auto rows = op.template get_row_reduction_destination_cooperative_tensor<A, W, float>();
    int wrong = y.get_capacity() != M * N / 32 || rows.get_capacity() != M / 8 || left.get_capacity() != M * K / 32;
    EACH(y, k) { auto at = y.get_multidimensional_index(k); wrong += any(ushort2(at[0], at[1]) != at_of<N>(lane, k)); }
    EACH(left, k) { auto at = left.get_multidimensional_index(k); wrong += any(ushort2(at[0], at[1]) != at_of<K>(lane, k)); }
    EACH(rows, k) wrong += rows.get_multidimensional_index(k)[0] != lane.row + k * 8;
    return wrong;
}
kernel void layout(device atomic_int &wrong [[buffer(0)]], uint li [[thread_index_in_simdgroup]], uint width [[threads_per_simdgroup]]) {
    Lane lane = lane_of(li);
    int n = width != 32;
    n += misplaced<16, 16, 64>(lane) + misplaced<16, 32, 32>(lane) + misplaced<16, 64, 16>(lane) + misplaced<16, 64, 32>(lane) +
         misplaced<16, 32, 64>(lane) + misplaced<16, 64, 64>(lane) + misplaced<32, 32, 64>(lane);
    atomic_fetch_add_explicit(&wrong, n, memory_order_relaxed);
}
