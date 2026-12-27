// The detector in plain 32-bit arithmetic, one operation per kernel.
#include <metal_stdlib>
using namespace metal;

constant int SIDE = 576, PATCH = 16, GRID = 36, WINDOW = 18, TOKENS = 325;

// Token of a place in the grid: windows one after another, each with its class token first
inline int token(int x, int y) {
    int w = (y / WINDOW) * 2 + x / WINDOW;
    return w * TOKENS + 1 + (y % WINDOW) * WINDOW + x % WINDOW;
}

kernel void patches(device const float *photo [[buffer(0)]], device float *out [[buffer(1)]], uint2 at [[thread_position_in_grid]]) {
    int t = token(at.x / PATCH, at.y / PATCH), k = (at.y % PATCH) * PATCH + at.x % PATCH;
    for (int c = 0; c < 3; c++) out[t * 768 + c * 256 + k] = photo[c * SIDE * SIDE + at.y * SIDE + at.x];
    if (at.y == 0 && at.x < 4) for (int c = 0; c < 768; c++) out[at.x * TOKENS * 768 + c] = 0; // class tokens
}

struct Dense { int M, N, K, act, biasRows, from, to; };
// out = act(in * weights + bias), weights as N x K
kernel void dense(device const float *in [[buffer(0)]], device const float4 *weights [[buffer(1)]], device const float *bias [[buffer(2)]],
                  device float *out [[buffer(3)]], constant Dense &p [[buffer(4)]], uint2 at [[thread_position_in_grid]]) {
    int n = at.x, m = at.y;
    device const float4 *x = (device const float4 *)(in + m * p.K), *w = weights + n * (p.K / 4);
    float s = 0;
    for (int k = 0; k < p.K / 4; k++) s += dot(x[k], w[k]);
    s += bias[(p.biasRows ? m * p.N : 0) + n];
    if (p.act == 2) s = max(s, 0.0f);
    out[m * p.N + n] = s;
}

// Error function, Abramowitz and Stegun 7.1.26: off by 1.5e-7 at most
inline float erf(float x) {
    float t = 1 / (1 + 0.3275911f * abs(x));
    float y = 1 - ((((1.061405429f * t - 1.453152027f) * t + 1.421413741f) * t - 0.284496736f) * t + 0.254829592f) * t * exp(-x * x);
    return x < 0 ? -y : y;
}
kernel void gelu(device float *x [[buffer(0)]], uint at [[thread_position_in_grid]]) { x[at] = 0.5f * x[at] * (1 + erf(x[at] * M_SQRT1_2_F)); }

struct Norm { int C; float eps; int silu; };
kernel void norm(device const float *in [[buffer(0)]], device const float *weight [[buffer(1)]], device const float *bias [[buffer(2)]],
                 device float *out [[buffer(3)]], constant Norm &p [[buffer(4)]], uint m [[thread_position_in_grid]]) {
    device const float *x = in + m * p.C;
    float mean = 0, var = 0;
    for (int c = 0; c < p.C; c++) mean += x[c];
    mean /= p.C;
    for (int c = 0; c < p.C; c++) var += (x[c] - mean) * (x[c] - mean);
    float s = rsqrt(var / p.C + p.eps);
    for (int c = 0; c < p.C; c++) {
        float y = (x[c] - mean) * s * weight[c] + bias[c];
        out[m * p.C + c] = p.silu ? y / (1 + exp(-y)) : y;
    }
}

struct Add { int C, scaled; };
// out = a + b * scale
kernel void add(device const float *a [[buffer(0)]], device const float *b [[buffer(1)]], device const float *scale [[buffer(2)]],
                device float *out [[buffer(3)]], constant Add &p [[buffer(4)]], uint2 at [[thread_position_in_grid]]) {
    int k = at.y * p.C + at.x;
    out[k] = a[k] + b[k] * (p.scaled ? scale[at.x] : 1);
}

struct Attend { int T, heads, D; };
// One threadgroup for each query and head; at = (head, query)
kernel void attend(device const float *q [[buffer(0)]], device const float *k [[buffer(1)]], device const float *v [[buffer(2)]],
                   device float *out [[buffer(3)]], constant Attend &p [[buffer(4)]], threadgroup float *s [[threadgroup(0)]],
                   uint2 at [[threadgroup_position_in_grid]], uint i [[thread_index_in_simdgroup]]) {
    int C = p.heads * p.D, base = at.y / p.T * p.T;
    device const float *x = q + at.y * C + at.x * p.D;
    float top = -INFINITY, sum = 0;
    for (int t = i; t < p.T; t += 32) {
        device const float *y = k + (base + t) * C + at.x * p.D;
        float d = 0;
        for (int c = 0; c < p.D; c++) d += x[c] * y[c];
        s[t] = d * rsqrt(float(p.D));
        top = max(top, s[t]);
    }
    top = simd_max(top);
    for (int t = i; t < p.T; t += 32) s[t] = exp(s[t] - top), sum += s[t];
    sum = simd_sum(sum);
    simdgroup_barrier(mem_flags::mem_threadgroup);
    for (int c = 0; c < p.D; c++) {
        float y = 0;
        for (int t = i; t < p.T; t += 32) y += s[t] * v[(base + t) * C + at.x * p.D + c];
        y = simd_sum(y);
        if (i == 0) out[at.y * C + at.x * p.D + c] = y / sum;
    }
}

// Puts one of the four features at its place in the grid
kernel void place(device const float *in [[buffer(0)]], device float *out [[buffer(1)]], constant int &which [[buffer(2)]], uint3 at [[thread_position_in_grid]]) {
    out[(at.y * GRID + at.x) * 1536 + which * 384 + at.z] = in[token(at.x, at.y) * 384 + at.z];
}

struct Copy { int C, from, fromC, to, toC; };
kernel void copy(device const float *in [[buffer(0)]], device float *out [[buffer(1)]], constant Copy &p [[buffer(2)]], uint2 at [[thread_position_in_grid]]) {
    out[at.y * p.toC + p.to + at.x] = in[at.y * p.fromC + p.from + at.x];
}

// 3 x 3, 128 to 128 channels, weights as out x 3 x 3 x in
kernel void conv(device const float *in [[buffer(0)]], device const float *weights [[buffer(1)]], device float *out [[buffer(2)]], uint3 at [[thread_position_in_grid]]) {
    float s = 0;
    for (int j = 0; j < 3; j++) for (int i = 0; i < 3; i++) {
        int2 p = int2(at.xy) + int2(i, j) - 1;
        if (any(p < 0) || any(p >= GRID)) continue;
        for (int c = 0; c < 128; c++) s += in[(p.y * GRID + p.x) * 128 + c] * weights[((at.z * 3 + j) * 3 + i) * 128 + c];
    }
    out[(at.y * GRID + at.x) * 128 + at.z] = s;
}

// The 300 places with the highest best score, best first, and their boxes
kernel void choose(device const float4 *logits [[buffer(0)]], device const float4 *deltas [[buffer(1)]], device const float4 *learned [[buffer(2)]],
                   device float4 *out [[buffer(3)]], uint at [[thread_position_in_grid]]) {
    float mine = max(max(logits[at].x, logits[at].y), max(logits[at].z, logits[at].w));
    int rank = 0;
    for (int k = 0; k < GRID * GRID; k++) {
        float s = max(max(logits[k].x, logits[k].y), max(logits[k].z, logits[k].w));
        rank += s > mine || (s == mine && k < int(at));
    }
    if (rank >= 300) return;
    float2 centre = (float2(at % GRID, at / GRID) + 0.5f) / GRID;
    float4 d = deltas[at], l = learned[rank];
    float2 xy = d.xy * 0.05f + centre, wh = exp(d.zw) * 0.05f;
    out[rank] = float4(l.xy * wh + xy, exp(l.zw) * wh);
}

kernel void waves(device const float4 *boxes [[buffer(0)]], device float *out [[buffer(1)]], constant float *divisors [[buffer(2)]], uint2 at [[thread_position_in_grid]]) {
    int part = at.x / 128, k = at.x % 128;
    float4 b = boxes[at.y];
    float x = (part == 0 ? b.y : part == 1 ? b.x : part == 2 ? b.z : b.w) * 6.2831854820251465f / divisors[k];
    out[at.y * 512 + at.x] = k % 2 ? cos(x) : sin(x);
}

// Deformable attention: 16 heads look at 2 points each; at = (channel, query)
kernel void look(device const float *values [[buffer(0)]], device const float2 *offsets [[buffer(1)]], device const float2 *scores [[buffer(2)]],
                 device const float4 *boxes [[buffer(3)]], device float *out [[buffer(4)]], uint2 at [[thread_position_in_grid]]) {
    int head = at.x / 16;
    float2 s = scores[at.y * 16 + head];
    s = exp(s - max(s.x, s.y));
    s /= s.x + s.y;
    float4 b = boxes[at.y];
    float sum = 0;
    for (int p = 0; p < 2; p++) {
        float2 place = (b.xy + offsets[at.y * 32 + head * 2 + p] / 2 * b.zw * 0.5f) * GRID - 0.5f, low = floor(place), f = place - low;
        for (int j = 0; j < 2; j++) for (int i = 0; i < 2; i++) {
            float2 c = low + float2(i, j);
            if (any(c < 0) || any(c >= GRID)) continue;
            sum += s[p] * (i ? f.x : 1 - f.x) * (j ? f.y : 1 - f.y) * values[(int(c.y) * GRID + int(c.x)) * 256 + at.x];
        }
    }
    out[at.y * 256 + at.x] = sum;
}

kernel void finish(device const float4 *boxes [[buffer(0)]], device const float4 *deltas [[buffer(1)]], device float4 *out [[buffer(2)]], uint at [[thread_position_in_grid]]) {
    float4 b = boxes[at], d = deltas[at];
    out[at] = float4(d.xy * b.zw + b.xy, exp(d.zw) * b.zw);
}
