// The detector on the GPU, by hand. See engine.h of the harness for the four functions, shaders.metal for the arithmetic.
#import <Foundation/Foundation.h>
#import <Metal/Metal.h>
#import <QuartzCore/QuartzCore.h>
#include <functional>
#include <map>
#include <memory>
#include <sys/file.h>
extern "C" {
#include "../harness/engine.h"
}
#include "build/shaders.h"
#include "onnx.hpp"

using Half = _Float16;
static const int GRID = 36, LINE = 37, PLACES = 1440, FIRST = LINE + 1; // places with their border, and a bit of room
static const int TOKENS = 1300, ROOM = 1312, ROWROOM = 304;

// Somewhere in one of the two buffers: weights, which never change, and scratch
struct At {
    int buffer; size_t offset;
    At operator+(size_t bytes) const { return {buffer, offset + bytes}; }
};
struct Arg { At at; size_t bytes; bool written; }; // bytes: how far the step may go, to find what depends on what
struct Step {
    std::string name, kernel, batchKernel; // the second for batches, if it is not the same
    id<MTLComputePipelineState> pipeline, batchPipeline;
    std::vector<Arg> args;
    std::vector<size_t> scratch;
    MTLSize groups, batchGroups, threads, batchThreads;
    bool barrier; // before it
};

struct Engine {
    id<MTLDevice> device = MTLCreateSystemDefaultDevice();
    id<MTLCommandQueue> queue = [device newCommandQueue];
    id<MTLLibrary> library;
    std::string path;
    std::unique_ptr<Onnx> file;
    std::vector<uint8_t> weights;
    size_t room = 0;
    std::vector<Step> steps;
    std::map<std::string, std::function<Floats(const uint8_t *)>> stages; // for comparisons with ONNX Runtime
    // Room for one photo on its way through the network
    struct Arena { id<MTLBuffer> scratch; id<MTLFence> fence; id<MTLCommandBuffer> commands; };
    static constexpr int GROUP = 4, GROUPS = 2; // photos that go in step in a batch, and such groups under way
    std::map<int, Arena> arenas;
    Arena &arena(int k) {
        Arena &a = arenas[k];
        if (!a.scratch) a = {[device newBufferWithLength:room options:MTLResourceStorageModeShared | MTLResourceHazardTrackingModeUntracked], [device newFence], nil};
        if (!a.scratch) throw std::runtime_error("no memory for a photo");
        return a;
    }
    id<MTLBuffer> fixed;
    id<MTLComputePipelineState> awake;
    At photo, wide, boxes, logits, directions;

    // ---- Weights

    const Onnx &onnx() {
        if (!file) file = std::make_unique<Onnx>(path);
        return *file;
    }
    template <class T> At weight(size_t n, std::function<void(T *)> fill) {
        size_t at = (weights.size() + 255) / 256 * 256;
        weights.resize(at + n * sizeof(T));
        fill((T *)(weights.data() + at));
        return {0, at};
    }
    // A matrix, K x N, as tiles of K x `tile` one after another
    template <class T> static void tiles(const Floats &w, int K, int N, int tile, T *to) {
        if (w.size() != size_t(K) * N) throw std::runtime_error("unexpected size of a matrix");
        for (int first = 0; first < N; first += tile)
            for (int k = 0; k < K; k++)
                for (int n = 0; n < tile; n++) *to++ = first + n < N ? w[k * N + first + n] : 0;
    }
    At halves(const Floats &v) { return weight<Half>(v.size(), [&](Half *to) { for (float x : v) *to++ = x; }); }
    At floats(const Floats &v) { return weight<float>(v.size(), [&](float *to) { for (float x : v) *to++ = x; }); }
    At matrix(const Floats &w, int K, int N, int tile) { return weight<Half>(size_t(K) * ((N + tile - 1) / tile * tile), [&](Half *to) { tiles(w, K, N, tile, to); }); }
    At pairs(const Floats &a, const Floats &b) { return weight<float>(a.size() * 2, [&](float *to) { for (size_t k = 0; k < a.size(); k++) *to++ = a[k], *to++ = b[k]; }); }
    static Floats joined(std::vector<Floats> all) {
        Floats v;
        for (auto &x : all) v.insert(v.end(), x.begin(), x.end());
        return v;
    }
    static Floats turned(const Floats &w, int rows) { // rows x columns to columns x rows
        size_t columns = w.size() / rows;
        Floats t(w.size());
        for (int r = 0; r < rows; r++) for (size_t c = 0; c < columns; c++) t[c * rows + r] = w[r * columns + c];
        return t;
    }
    // Several K x N matrices side by side
    static Floats beside(std::vector<Floats> all, int K) {
        Floats v;
        for (int k = 0; k < K; k++) for (auto &w : all) { size_t N = w.size() / K; v.insert(v.end(), w.begin() + k * N, w.begin() + (k + 1) * N); }
        return v;
    }
    // A layer norm put into the matrix that follows it: w becomes diag(scale) w; u = scale w and b + shift w are returned as pairs
    static void fold(Floats &w, Floats &u, Floats &b, const Floats &scale, const Floats &shift) {
        size_t K = scale.size(), N = w.size() / K;
        std::vector<double> x(N), y(N);
        for (size_t k = 0; k < K; k++) for (size_t n = 0; n < N; n++) {
            float &v = w[k * N + n];
            y[n] += double(shift[k]) * v;
            v *= scale[k];
            x[n] += v;
        }
        u.resize(N);
        for (size_t n = 0; n < N; n++) u[n] = x[n], b[n] += y[n];
    }
    static void multiply(Floats &v, float by) { for (float &x : v) x *= by; }

    // ---- Steps

    At space(size_t bytes) { size_t at = room; room += (bytes + 255) / 256 * 256; return {1, at}; }
    void step(const std::string &name, const char *kernel, std::vector<Arg> args, MTLSize groups, int threads, std::vector<size_t> scratch = {}) {
        bool barrier = false;
        for (size_t s = steps.size(); s-- > 0 && !barrier;) {
            for (auto &a : steps[s].args) for (auto &b : args)
                barrier |= (a.written || b.written) && a.at.buffer == b.at.buffer && a.at.offset < b.at.offset + b.bytes && b.at.offset < a.at.offset + a.bytes;
            if (steps[s].barrier) break;
        }
        steps.push_back({name, kernel, kernel, nil, nil, args, scratch, groups, groups, MTLSizeMake(threads, 1, 1), MTLSizeMake(threads, 1, 1), barrier});
    }
    // Another shape for the last step in batches
    void inBatches(const char *kernel, MTLSize groups, int threads) { steps.back().batchKernel = kernel, steps.back().batchGroups = groups, steps.back().batchThreads = MTLSizeMake(threads, 1, 1); }
    static Arg in(At at, size_t bytes = 1) { return {at, bytes, false}; }
    static Arg out(At at, size_t bytes) { return {at, bytes, true}; }

    void build() {
        const Onnx &o = onnx();
        const std::string B = "/backbone/backbone.0/encoder/encoder/", b = "backbone.0.encoder.encoder.";
        const size_t X = ROOM * 384 * 2, STATS = ROOM * 12 * 8;
        auto rows = [](At at, int rows, int columns) {
            return [=](const uint8_t *m) { auto *h = (const Half *)(m + at.offset); return Floats(h, h + rows * columns); };
        };
        auto grid = [](At at, int channels) {
            return [=](const uint8_t *m) {
                Floats v;
                for (int y = 0; y < GRID; y++) for (int x = 0; x < GRID; x++) { auto *h = (const Half *)(m + at.offset) + (FIRST + y * LINE + x) * channels; v.insert(v.end(), h, h + channels); }
                return v;
            };
        };

        // Patches; the bias of each token holds its position too
        // Buffers whose times do not overlap share memory: the less there is, the more of it the caches hold, which counts most
        // when the GPU is hot. The hidden numbers of the MLP need as much as the result of attention with its queries, keys
        // and values. Not when the stages are to be looked at.
        const bool apart = getenv("DETECT_FRESH");
        static_assert(3 * SIDE * SIDE * 4 <= ROOM * 1536 * 2);
        wide = space(ROOM * 1536 * 2 + (ROOM - TOKENS) * 768);
        photo = apart ? space(3 * SIDE * SIDE * 4) : wide;
        Floats places = o.values(b + "embeddings.position_embeddings"), first = o.values(b + "embeddings.cls_token");
        Floats bias = o.values(b + "embeddings.patch_embeddings.projection.bias"), table(ROOM * 384);
        for (int t = 0; t < TOKENS; t++) {
            int w = t / 325, k = t % 325 - 1, at = k < 0 ? 0 : 1 + (w / 2 * 18 + k / 18) * GRID + w % 2 * 18 + k % 18;
            for (int c = 0; c < 384; c++) table[t * 384 + c] = places[at * 384 + c] + (k < 0 ? first : bias)[c];
        }
        // Statistics of the rows: of the results of blocks 2, 5, 8 and 11, which the projector needs, and others
        At kept = space(STATS * 4), stats = space(STATS), sums = space(STATS), turn = space(X), x = turn;
        At features[4] = {space(X), space(X), space(X), space(X)}, cut = apart ? space(2 * X) : features[0]; // and [1]
        step("cut", "cut", {in(photo, 3 * SIDE * SIDE * 4), out(cut, ROOM * 768 * 2)}, MTLSizeMake(ROOM / 4, 1, 1), 256);
        step("patches", "patches", {in(cut, ROOM * 768 * 2), in(matrix(turned(o.values(b + "embeddings.patch_embeddings.projection.weight"), 384), 768, 384, 32)), in(halves(Floats(384))), in(halves(table)), out(x, X), out(stats, STATS)}, MTLSizeMake(6, ROOM / 16, 1), 64);
        inBatches("patches_batch", MTLSizeMake(6, ROOM / 32, 1), 64);
        stages[B + "embeddings/Concat_1_output_0"] = rows(x, TOKENS, 384);

        const At qkv = apart ? space(ROOM * 1152 * 2) : wide, six = weight<int>(1, [](int *n) { *n = 6; });
        At now = stats;
        for (int l = 0; l < 12; l++) {
            const std::string N = std::to_string(l), L = B + "encoder/layer." + N + "/", w = b + "encoder.layer." + N + ".", A = L + "attention/attention/";
            std::vector<Floats> ws, bs;
            for (const char *part : {"query", "key", "value"}) {
                Floats m = o.of(A + part + "/MatMul_output_0"), v = o.of(A + part + "/Add_output_0");
                if (part[0] != 'v') multiply(m, sqrtf(0.125f)), multiply(v, sqrtf(0.125f)); // together 1 / sqrt(64)
                ws.push_back(m), bs.push_back(v);
            }
            auto enter = [&](Floats m, Floats bias, const std::string &norm, int N) {
                Floats u;
                fold(m, u, bias, o.values(norm + ".weight"), o.values(norm + ".bias"));
                return std::pair{matrix(m, 384, N, 32), pairs(u, bias)};
            };
            auto leave = [&](const std::string &layer, const std::string &scale, int K) {
                Floats m = o.of(layer + "/MatMul_output_0"), v = o.of(layer + "/Add_output_0"), s = o.values(scale);
                for (size_t k = 0; k < m.size(); k++) m[k] *= s[k % 384];
                for (int k = 0; k < 384; k++) v[k] *= s[k];
                return std::pair{matrix(m, K, 384, 32), halves(v)};
            };
            auto [w1, b1] = enter(beside(ws, 384), joined(bs), w + "norm1", 1152);
            step("project", "project", {in(x, X), in(now, STATS), in(w1), in(b1), out(qkv, ROOM * 1152 * 2)}, MTLSizeMake(18, ROOM / 32, 1), 64);
            At seen = apart ? space(X) : wide + (ROOM * 1536 * 2 - TOKENS * 768); // its last rows, which nothing writes, stay 0 behind `wide`
            bool all = l == 3 || l == 6 || l == 9;
            step(all ? "world" : "window", all ? "world" : "window", {in(qkv, ROOM * 768 * 2), out(seen, X), in(six), in(qkv + ROOM * 768 * 2, X)}, all ? MTLSizeMake(41, 6, 1) : MTLSizeMake(11, 6, 4), 64);
            if (!all) inBatches("window", MTLSizeMake(7, 6, 4), 96);
            stages[A + "Reshape_3_output_0"] = rows(seen, TOKENS, 384);
            auto [w2, b2] = leave(L + "attention/output/dense", w + "layer_scale1.lambda1", 384);
            At y = apart ? space(X) : turn; // in place, as the next one, except where x is kept for the projector
            step("join", "join", {in(seen, X), in(w2), in(b2), in(x, X), out(y, X), out(sums, STATS)}, MTLSizeMake(6, ROOM / 16, 1), 64);
            inBatches("join_batch", MTLSizeMake(6, ROOM / 32, 1), 64);
            auto [w3, b3] = enter(o.of(L + "mlp/fc1/MatMul_output_0"), o.of(L + "mlp/fc1/Add_output_0"), w + "norm2", 1536);
            step("widen", "widen", {in(y, X), in(sums, STATS), in(w3), in(b3), out(wide, ROOM * 1536 * 2)}, MTLSizeMake(12, ROOM / 32, 1), 128);
            auto [w4, b4] = leave(L + "mlp/fc2", w + "layer_scale2.lambda1", 1536);
            At z = l % 3 == 2 ? features[l / 3] : apart ? space(X) : turn, next = l % 3 == 2 ? kept + l / 3 * STATS : stats;
            step("narrow", "narrow", {in(wide, ROOM * 1536 * 2), in(w4), in(b4), in(y, X), out(z, X), out(next, STATS)}, MTLSizeMake(6, ROOM / 16, 1), 64);
            inBatches("narrow_batch", MTLSizeMake(6, ROOM / 32, 1), 64);
            stages[L + "Add_1_output_0"] = rows(z, TOKENS, 384);
            x = z, now = next;
        }
        project(features, kept, STATS, grid);
        decode(grid, rows);
    }

    At memory;
    template <class Grid> void project(At *features, At kept, size_t STATS, Grid grid) {
        const Onnx &o = onnx();
        const std::string b = "backbone.0.encoder.encoder.", P = "/backbone/backbone.0/projector/stages.0/", M = P + "stages.0.0/";
        auto scales = [&](const std::string &name) { return std::pair{o.of(name + "Mul_output_0"), o.of(name + "Add_1_output_0")}; };
        Floats m = turned(o.of(M + "cv1/conv/Conv_output_0"), 256), us;
        std::vector<Floats> ws;
        for (int f = 0; f < 4; f++) {
            Floats part(m.begin() + f * 384 * 256, m.begin() + (f + 1) * 384 * 256), u, bias(256), t(part.size());
            fold(part, u, bias, o.values(b + "layernorm.weight"), o.values(b + "layernorm.bias"));
            tiles(part, 384, 256, 32, t.data());
            ws.push_back(t);
            for (int c = 0; c < 256; c++) us.push_back(u[c]), us.push_back(bias[c]);
        }
        auto [s1, t1] = scales(M + "cv1/bn/");
        size_t C256 = PLACES * 256 * 2, C128 = PLACES * 128 * 2, X = ROOM * 384 * 2;
        At base = space(C256), y = base + C128; // two grids of 128 channels, and the second goes on
        step("gather", "gather", {in(features[0], X), in(features[1], X), in(features[2], X), in(features[3], X), in(kept, STATS * 4), in(halves(joined(ws))), in(floats(us)), in(pairs(s1, t1)), out(base, C256)}, MTLSizeMake(ROOM / 16, 1, 1), 256, {2048});
        inBatches("gather_batch", MTLSizeMake(ROOM / 32, 1, 1), 256);
        stages[M + "cv1/act/Mul_output_0+"] = [one = grid(base, 128), two = grid(y, 128)](const uint8_t *m) {
            Floats a = one(m), b = two(m), v;
            for (size_t k = 0; k < a.size(); k += 128) v.insert(v.end(), a.begin() + k, a.begin() + k + 128), v.insert(v.end(), b.begin() + k, b.begin() + k + 128);
            return v;
        };
        At parts[3];
        for (int l = 0; l < 3; l++) for (const char *part : {"/cv1", "/cv2"}) {
            const std::string name = M + "m." + std::to_string(l) + part;
            Floats c = o.of(name + "/conv/Conv_output_0"); // out x in x 3 x 3
            auto [s, t] = scales(name + "/bn/");
            At weights = weight<Half>(c.size(), [&](Half *to) {
                for (int tile = 0; tile < 8; tile++) for (int k = 0; k < 9; k++) for (int i = 0; i < 128; i++) for (int n = 0; n < 16; n++) *to++ = c[((tile * 16 + n) * 128 + i) * 9 + k];
            });
            At z = space(C128);
            step("convolve", "convolve", {in(y, C128), in(weights), in(pairs(s, t)), out(z, C128)}, MTLSizeMake(84, 1, 1), 256, {1024});
            stages[name + "/act/Mul_output_0+"] = grid(z, 128);
            y = parts[l] = z;
        }
        Floats c = turned(o.of(M + "cv2/conv/Conv_output_0"), 256);
        At weights = weight<Half>(c.size(), [&](Half *to) {
            for (int tile = 0; tile < 8; tile++) for (int k = 0; k < 640; k++) for (int n = 0; n < 32; n++) *to++ = c[k * 256 + tile * 32 + n];
        });
        auto [s2, t2] = scales(M + "cv2/bn/");
        auto [s3, t3] = scales(P + "stages.0.1/");
        memory = space(C256);
        step("fuse", "fuse", {in(base, C256), in(parts[0], C128), in(parts[1], C128), in(parts[2], C128), in(weights), in(pairs(joined({s2, s3}), joined({t2, t3}))), out(memory, C256)}, MTLSizeMake(84, 1, 1), 256, {2048});
        inBatches("fuse_batch", MTLSizeMake(42, 1, 1), 256);
        stages[P + "stages.0.1/Add_1_output_0+"] = grid(memory, 256);
    }

    template <class Grid, class Rows> void decode(Grid, Rows rows) {
        const Onnx &o = onnx();
        const std::string T = "/transformer/", t = "transformer.";
        const size_t C256 = PLACES * 256 * 2, Q = ROWROOM * 256 * 2;
        auto w = [&](const std::string &name) { return o.of(name + "/MatMul_output_0"); };
        auto b = [&](const std::string &name) { return o.of(name + "/Add_output_0"); };
        auto wb = [&](const std::string &name) { return pairs(o.values(name + ".weight"), o.values(name + ".bias")); };
        auto tiled = [&](const Floats &m, int K, int N, int tile) { Floats v(size_t(K) * ((N + tile - 1) / tile * tile)); tiles(m, K, N, tile, v.data()); return v; };
        auto wider = [](Floats v, size_t n) { v.resize(n); return v; };
        const std::string D = T + "decoder/layers.";
        auto name = [&](int l) { return D + std::to_string(l) + "/"; };

        At seen[4];
        for (int l = 0; l < 4; l++) {
            const std::string C = name(l) + "cross_attn/value_proj";
            seen[l] = space(C256);
            step("values", "values", {in(memory, C256), in(matrix(w(C), 256, 256, 32)), in(halves(b(C))), out(seen[l], C256)}, MTLSizeMake(4, 84, 1), 64);
        }
        At e = space(C256), scores = space(PLACES * 4), chosen = space(ROWS * 4), refs = space(ROWS * 16), position = space(Q), both = space(Q);
        step("encode", "encode", {in(memory, C256), in(matrix(w(T + "enc_output.0"), 256, 256, 64)), in(floats(b(T + "enc_output.0"))), in(wb(t + "enc_output_norm.0")), out(e, C256)}, MTLSizeMake(84, 1, 1), 128, {512});
        step("score", "score", {in(e, C256), in(floats(w(T + "enc_out_class_embed.0"))), in(floats(b(T + "enc_out_class_embed.0"))), out(scores, PLACES * 4)}, MTLSizeMake(1, 1344, 1), 32);
        step("choose", "choose", {in(scores, PLACES * 4), out(chosen, ROWS * 4)}, MTLSizeMake(1, 1344, 1), 32);
        const std::string R = T + "enc_out_bbox_embed.0/layers.", H = T + "decoder/ref_point_head/layers.";
        At start = halves(wider(o.values("onnx::Expand_4797"), ROWROOM * 256));
        step("refer", "refer", {in(e, C256), in(chosen, ROWS * 4),
             in(halves(joined({tiled(w(R + "0"), 256, 256, 32), tiled(w(R + "1"), 256, 256, 32), tiled(w(R + "2"), 256, 4, 8), tiled(w(H + "0"), 512, 256, 32), tiled(w(H + "1"), 256, 256, 32)}))),
             in(floats(joined({b(R + "0"), b(R + "1"), wider(b(R + "2"), 8), b(H + "0"), b(H + "1")}))), in(floats(o.values("onnx::Expand_4815"))), in(floats(o.values(T + "decoder/Constant_7_output_0"))), in(start),
             out(refs, ROWS * 16), out(position, Q), out(both, Q)}, MTLSizeMake(19, 1, 1), 256, {16 * 512 * 2, 16 * 256 * 2, 16 * 32});
        stages[T + "Concat_10_output_0"] = [refs](const uint8_t *m) { auto *f = (const float *)(m + refs.offset); return Floats(f, f + ROWS * 4); };
        stages[T + "decoder/ref_point_head/layers.1/Add_output_0"] = rows(position, ROWS, 256);

        At x = start, qkv = space(ROWROOM * 24 * 32 * 2), a = space(Q), raw = space(Q), wide = getenv("DETECT_FRESH") ? space(ROWROOM * 2048 * 2) : this->wide, eight = weight<int>(1, [](int *n) { *n = 8; });
        for (int l = 0; l < 4; l++) {
            const std::string L = name(l), S = L + "self_attn/", C = L + "cross_attn/", d = t + "decoder.layers." + std::to_string(l) + ".";
            Floats wq = o.of(S + "MatMul_output_0"), wk = o.of(S + "MatMul_1_output_0"), bq = o.of(S + "Add_output_0"), bk = o.of(S + "Add_1_output_0");
            for (auto *v : {&wq, &wk, &bq, &bk}) multiply(*v, powf(32, -0.25f));
            step("dense_heads", "dense_heads", {in(both, Q), in(matrix(beside({wq, wk}, 256), 256, 512, 32)), in(floats(joined({bq, bk}))), out(qkv, ROWROOM * 512 * 2)}, MTLSizeMake(8, 19, 1), 64);
            Floats wv = o.of(S + "MatMul_2_output_0"), bv = o.of(S + "Add_2_output_0");
            At values = qkv + ROWROOM * 512 * 2;
            if (l) step("dense_heads", "dense_heads", {in(x, Q), in(matrix(wv, 256, 256, 32)), in(floats(bv)), out(values, Q)}, MTLSizeMake(4, 19, 1), 64);
            else { // the queries start the same for every photo, so these values are the same too
                Floats v(ROWROOM * 256), from = o.values("onnx::Expand_4797");
                for (int r = 0; r < ROWS; r++) for (int c = 0; c < 256; c++) {
                    double sum = bv[c];
                    for (int k = 0; k < 256; k++) sum += double(from[r * 256 + k]) * wv[k * 256 + c];
                    v[(c / 32 * ROWROOM + r) * 32 + c % 32] = sum;
                }
                values = halves(v);
            }
            step("queries", "queries", {in(qkv, ROWROOM * 512 * 2), out(a, Q), in(eight), in(values, Q)}, MTLSizeMake(10, 8, 1), 64);
            At z = space(Q), v = space(Q);
            step("cross", "cross", {in(a, Q), in(x, Q), in(position, Q), in(matrix(turned(o.values(d + "self_attn.out_proj.weight"), 256), 256, 256, 32)), in(floats(o.values(d + "self_attn.out_proj.bias"))), in(wb(d + "norm1")),
                                    in(matrix(beside({w(C + "sampling_offsets"), w(C + "attention_weights")}, 256), 256, 96, 32)), in(floats(joined({b(C + "sampling_offsets"), b(C + "attention_weights")}))), in(refs, ROWS * 16), in(seen[l], C256),
                                    in(matrix(w(C + "output_proj"), 256, 256, 32)), in(floats(b(C + "output_proj"))), in(wb(d + "norm2")), out(z, Q)},
                 MTLSizeMake(19, 1, 1), 256, {1024, 16 * 256 * 2, 16 * 256 * 2, 16 * 96 * 4});
            step("dense_relu", "dense_relu", {in(z, Q), in(matrix(w(L + "linear1"), 256, 2048, 32)), in(floats(b(L + "linear1"))), out(wide, ROWROOM * 2048 * 2)}, MTLSizeMake(16, 19, 1), 128);
            step("shrink", "shrink", {in(wide, ROWROOM * 2048 * 2), in(matrix(w(L + "linear2"), 2048, 256, 32)), in(floats(b(L + "linear2"))), in(z, Q), out(raw, Q)}, MTLSizeMake(8, 19, 1), 128, {16 * 32 * 4 * 4});
            inBatches("shrink_batch", MTLSizeMake(4, 19, 1), 64);
            step("normal", "normal", {in(raw, Q), in(wb(d + "norm3")), in(position, Q), out(v, Q), out(both, Q)}, MTLSizeMake(1, ROWROOM, 1), 32);
            stages[L + "norm3/LayerNormalization_output_0"] = rows(v, ROWS, 256);
            x = v;
        }
        auto head = [&](const std::string &name, int N, const std::string &sum) {
            return std::pair{joined({tiled(w(name + "0"), 256, 256, 32), tiled(w(name + "1"), 256, 256, 32), tiled(w(name + "2"), 256, N, 8)}),
                             joined({b(name + "0"), b(name + "1"), wider(sum.empty() ? b(name + "2") : o.of(sum), 8)})};
        };
        auto [w1, b1] = head("/bbox_embed/layers.", 4, "");
        auto [w2, b2] = head("/orient_embed/layers.", 2, "directions");
        boxes = space(ROWS * 16), logits = space(ROWS * 16), directions = space(ROWS * 8);
        step("answer", "answer", {in(x, Q), in(wb(t + "decoder.norm")), in(halves(joined({w1, w2, tiled(w("/class_embed"), 256, 4, 8)}))), in(floats(joined({b1, b2, wider(o.of("logits"), 8)}))), in(refs, ROWS * 16), out(boxes, ROWS * 16), out(logits, ROWS * 16), out(directions, ROWS * 8)},
             MTLSizeMake(19, 2, 1), 256, {16 * 256 * 2, 16 * 256 * 2, 16 * 256 * 2, 2 * 16 * 32});
        for (auto [name, at, columns] : {std::tuple{"boxes", boxes, 4}, {"logits", logits, 4}, {"directions", directions, 2}})
            stages[name] = [at = at, columns = columns](const uint8_t *m) { auto *f = (const float *)(m + at.offset); return Floats(f, f + ROWS * columns); };
    }

    // ---- Opening. What takes long is kept in files of $DETECT_CACHE: the weights as the shaders want them, together with the
    // list of steps, and the compiled pipelines. Their names hold a hash of all that they depend on.

    struct Kept { // goes through the fields of the plan, to write or to read them
        std::string bytes; size_t at = 0; bool reading;
        void raw(void *p, size_t n) {
            if (!reading) { bytes.append((const char *)p, n); return; }
            if (at + n > bytes.size()) throw std::runtime_error("damaged file");
            memcpy(p, bytes.data() + at, n), at += n;
        }
        template <class T> void one(T &v) { static_assert(std::is_trivially_copyable_v<T>); raw(&v, sizeof v); }
        void one(std::string &v) { size_t n = v.size(); one(n); if (reading) v.resize(std::min(n, bytes.size())); raw(v.data(), n); }
        template <class T> void one(std::vector<T> &v) { size_t n = v.size(); one(n); if (reading) v.resize(std::min(n, bytes.size())); for (size_t k = 0; k < n; k++) one(v[k]); }
        void one(Step &s) { one(s.name), one(s.kernel), one(s.batchKernel), one(s.args), one(s.scratch), one(s.groups), one(s.batchGroups), one(s.threads), one(s.batchThreads), one(s.barrier); }
    };
    void plan(Kept &k) { k.one(room), k.one(photo), k.one(boxes), k.one(logits), k.one(directions), k.one(steps); }

    static constexpr size_t PAGE = 16384;
    std::unique_ptr<Mapped> prepared;
    // A file has the length of the plan and of the weights, the plan, and from the next page on the weights
    bool load(const std::string &from) {
        auto m = std::make_unique<Mapped>(from);
        size_t head[2];
        if (m->size < sizeof head) return false;
        memcpy(head, m->data, sizeof head);
        size_t start = (sizeof head + head[0] + PAGE - 1) / PAGE * PAGE;
        if (m->size != start + head[1]) return false;
        Kept k{std::string((const char *)m->data + sizeof head, head[0]), 0, true};
        plan(k);
        fixed = [device newBufferWithBytesNoCopy:(void *)(m->data + start) length:head[1] options:MTLResourceStorageModeShared | MTLResourceHazardTrackingModeUntracked deallocator:nil];
        prepared = std::move(m);
        return fixed != nil;
    }
    void save(const std::string &to) {
        Kept k{"", 0, false};
        plan(k);
        size_t head[2] = {k.bytes.size(), weights.size()}, start = (sizeof head + head[0] + PAGE - 1) / PAGE * PAGE;
        const std::string part = to + "." + std::to_string(getpid());
        FILE *f = fopen(part.c_str(), "wb");
        if (!f) return;
        bool good = fwrite(head, sizeof head, 1, f) == 1 && fwrite(k.bytes.data(), head[0], 1, f) == 1 && !fseek(f, start, SEEK_SET) && fwrite(weights.data(), weights.size(), 1, f) == 1;
        good &= !fclose(f);
        if (!good || rename(part.c_str(), to.c_str())) unlink(part.c_str());
    }
    static uint64_t hash(const void *p, size_t n, uint64_t h = 14695981039346656037ull) { // FNV-1a
        for (size_t k = 0; k < n; k++) h = (h ^ ((const uint8_t *)p)[k]) * 1099511628211ull;
        return h;
    }

    // The shaders know by heart where the library keeps the elements of its tiles. That holds for this GPU and this macOS, so it
    // is checked whenever the pipelines are compiled for a new one, and the engine rather fails than answers wrongly.
    void checkLayout(id<MTLComputePipelineState> layout) {
        id<MTLBuffer> wrong = [device newBufferWithLength:4 options:MTLResourceStorageModeShared];
        id<MTLCommandBuffer> commands = [queue commandBuffer];
        id<MTLComputeCommandEncoder> encoder = [commands computeCommandEncoder];
        [encoder setComputePipelineState:layout];
        [encoder setBuffer:wrong offset:0 atIndex:0];
        [encoder dispatchThreadgroups:MTLSizeMake(1, 1, 1) threadsPerThreadgroup:MTLSizeMake(32, 1, 1)];
        [encoder endEncoding];
        [commands commit];
        finish(commands);
        if (*(int *)wrong.contents) throw std::runtime_error("this GPU or macOS keeps the elements of cooperative tensors in another order than the shaders assume");
    }
    void compile(const std::string &cache) {
        NSError *error = nil;
        MTLCompileOptions *options = [MTLCompileOptions new];
        options.languageVersion = MTLLanguageVersion4_0;
        library = [device newLibraryWithSource:[[NSString alloc] initWithBytes:shaders_metal length:shaders_metal_len encoding:NSUTF8StringEncoding] options:options error:&error];
        if (!library) throw std::runtime_error(error.localizedDescription.UTF8String);
        NSURL *url = cache.empty() ? nil : [NSURL fileURLWithPath:@(cache.c_str())];
        MTLBinaryArchiveDescriptor *a = [MTLBinaryArchiveDescriptor new];
        a.url = url && access(cache.c_str(), R_OK) == 0 ? url : nil;
        id<MTLBinaryArchive> archive = url ? [device newBinaryArchiveWithDescriptor:a error:nil] : nil;
        std::map<std::string, id<MTLComputePipelineState>> pipelines;
        auto pipeline = [&](const std::string &kernel) {
            auto &p = pipelines[kernel];
            if (!p) {
                MTLComputePipelineDescriptor *d = [MTLComputePipelineDescriptor new];
                d.computeFunction = [library newFunctionWithName:@(kernel.c_str())];
                if (!d.computeFunction) throw std::runtime_error("no kernel " + kernel);
                d.threadGroupSizeIsMultipleOfThreadExecutionWidth = YES;
                if (archive) d.binaryArchives = @[archive];
                p = [device newComputePipelineStateWithDescriptor:d options:0 reflection:nil error:&error];
                if (!p) throw std::runtime_error(error.localizedDescription.UTF8String);
                if (archive && !a.url) [archive addComputePipelineFunctionsWithDescriptor:d error:nil];
            }
            return p;
        };
        for (auto &s : steps) s.pipeline = pipeline(s.kernel), s.batchPipeline = pipeline(s.batchKernel);
        awake = pipeline("awake");
        if (!a.url) checkLayout(pipeline("layout"));
        if (archive && !a.url) [archive serializeToURL:url error:nil];
    }

    explicit Engine(const char *onnx) : path(onnx) {
        std::string plans, code;
        if (const char *cache = getenv("DETECT_CACHE"); cache && !getenv("DETECT_FRESH")) {
            struct stat s = {};
            stat(onnx, &s);
            const std::string here = std::string(device.name.UTF8String) + NSProcessInfo.processInfo.operatingSystemVersionString.UTF8String;
            uint64_t shaders = hash(shaders_metal, shaders_metal_len, hash(here.data(), here.size())), h = hash(SOURCES, strlen(SOURCES), shaders);
            h = hash(onnx, strlen(onnx), h), h = hash(&s.st_size, sizeof s.st_size, h), h = hash(&s.st_mtimespec, sizeof s.st_mtimespec, h);
            const std::string system = [NSProcessInfo processInfo].operatingSystemVersionString.UTF8String, gpu = device.name.UTF8String;
            shaders = hash(system.data(), system.size(), hash(gpu.data(), gpu.size(), shaders));
            [[NSFileManager defaultManager] createDirectoryAtPath:@(cache) withIntermediateDirectories:YES attributes:nil error:nil];
            plans = std::string(cache) + "/detect-" + std::to_string(h) + ".weights", code = std::string(cache) + "/detect-" + std::to_string(shaders) + ".pipelines";
        }
        bool ready = false;
        if (!plans.empty()) try { ready = load(plans); } catch (const std::exception &) {}
        if (!ready) {
            steps.clear(), room = 0;
            build();
            file.reset();
            weights.resize((weights.size() + PAGE - 1) / PAGE * PAGE);
            fixed = [device newBufferWithBytes:weights.data() length:weights.size() options:MTLResourceStorageModeShared | MTLResourceHazardTrackingModeUntracked];
            if (!plans.empty()) save(plans);
            weights = {};
        }
        compile(code);
        arena(0);
    }

    void encode(id<MTLComputeCommandEncoder> encoder, const Step &s, id<MTLBuffer> scratch, bool batch = false) {
        [encoder setComputePipelineState:batch ? s.batchPipeline : s.pipeline];
        for (size_t k = 0; k < s.args.size(); k++) [encoder setBuffer:s.args[k].at.buffer ? scratch : fixed offset:s.args[k].at.offset atIndex:k];
        for (size_t k = 0; k < s.scratch.size(); k++) [encoder setThreadgroupMemoryLength:s.scratch[k] atIndex:k];
        [encoder dispatchThreadgroups:batch ? s.batchGroups : s.groups threadsPerThreadgroup:batch ? s.batchThreads : s.threads];
    }
    static void finish(id<MTLCommandBuffer> commands) {
        [commands waitUntilCompleted];
        if (commands.error) throw std::runtime_error(commands.error.localizedDescription.UTF8String);
    }
    // The steps from `first` up to `last`. Command buffers of one queue may overlap, and the buffers are not tracked by Metal,
    // so the second part of a photo has to wait for a fence; those of different photos share nothing that is written.
    id<MTLCommandBuffer> submit(Arena &a, size_t first, size_t last, uint64_t signal = 0) {
        id<MTLCommandBuffer> commands = [queue commandBufferWithUnretainedReferences];
        id<MTLComputeCommandEncoder> encoder = [commands computeCommandEncoderWithDispatchType:MTLDispatchTypeConcurrent];
        if (first) [encoder waitForFence:a.fence];
        for (size_t k = first; k < last; k++) {
            if (steps[k].barrier && k > first) [encoder memoryBarrierWithScope:MTLBarrierScopeBuffers];
            encode(encoder, steps[k], a.scratch);
        }
        if (last < steps.size()) [encoder updateFence:a.fence];
        [encoder endEncoding];
        if (signal) [commands encodeSignalEvent:done value:signal];
        [commands commit];
        return commands;
    }
    // An idle GPU takes 90 us from commit to start, one that runs takes 40. So one SIMD group counts for about 0.15 ms, which
    // is longer than it takes to copy the photo.
    void wake() {
        id<MTLCommandBuffer> commands = [queue commandBufferWithUnretainedReferences];
        id<MTLComputeCommandEncoder> encoder = [commands computeCommandEncoder];
        [encoder setComputePipelineState:awake];
        [encoder dispatchThreadgroups:MTLSizeMake(1, 1, 1) threadsPerThreadgroup:MTLSizeMake(32, 1, 1)];
        [encoder endEncoding];
        [commands commit];
    }
    // The GPU starts on the first steps while the processor still encodes the rest
    void start(Arena &a, const float *in) {
        double start = CACurrentMediaTime();
        wake();
        memcpy((uint8_t *)a.scratch.contents + photo.offset, in, 3 * SIDE * SIDE * 4);
        double copied = CACurrentMediaTime();
        mark(a);
        id<MTLCommandBuffer> first = submit(a, 0, 6);
        double ready = CACurrentMediaTime();
        middle = submit(a, 6, steps.size() - TAIL);
        a.commands = submit(a, steps.size() - TAIL, steps.size(), ++turn);
        times[0] = copied - start, times[1] = ready - copied, times[2] = ready, one = first;
    }
    // An answer that the GPU has not written still has the mark. Then the command buffer is asked what went wrong.
    static constexpr uint32_t MARK = 0x7fc0dead; // a NaN that no arithmetic gives
    template <typename F> void answers(Arena &a, F f) {
        uint8_t *m = (uint8_t *)a.scratch.contents;
        for (auto [at, n] : {std::pair(boxes, ROWS * 4), {logits, ROWS * 4}, {directions, ROWS * 2}}) for (int k = 0; k < n; k++) f(((uint32_t *)(m + at.offset))[k]);
    }
    void mark(Arena &a) { answers(a, [](uint32_t &v) { v = MARK; }); }
    bool marked(Arena &a) {
        bool any = false;
        answers(a, [&](uint32_t &v) { any |= v == MARK; });
        return any;
    }
    // `waitUntilCompleted` returns 60 us after the end. So the thread sleeps only until the last steps, and polls an event for those.
    void collect(Arena &a, float *b, float *l, float *d) {
        [middle waitUntilCompleted];
        const double until = CACurrentMediaTime() + 500e-6;
        while (done.signaledValue < turn && CACurrentMediaTime() < until) for (int k = 0; k < 20; k++) __builtin_arm_yield();
        if (done.signaledValue < turn || marked(a)) [a.commands waitUntilCompleted];
        for (auto c : {a.commands, middle, one}) if (c.error) throw std::runtime_error(c.error.localizedDescription.UTF8String);
        if (marked(a)) throw std::runtime_error("the GPU left a photo without an answer");
        double end = CACurrentMediaTime();
        times[2] = one.GPUStartTime - times[2], times[3] = middle.GPUEndTime - one.GPUStartTime, times[4] = end - middle.GPUEndTime;
        a.commands = middle = one = nil;
        take(a, b, l, d);
        times[5] = CACurrentMediaTime() - end;
    }
    void take(Arena &a, float *b, float *l, float *d) {
        const uint8_t *m = (const uint8_t *)a.scratch.contents;
        memcpy(b, m + boxes.offset, ROWS * 16), memcpy(l, m + logits.offset, ROWS * 16), memcpy(d, m + directions.offset, ROWS * 8);
    }
    id<MTLCommandBuffer> one;
    id<MTLSharedEvent> done = [device newSharedEvent];
    uint64_t turn = 0;
    id<MTLCommandBuffer> middle;
    static constexpr int TAIL = 20; // steps, about 0.15 ms
    double times[6] = {}; // of the last single call, in s: copy in, encode the first part, commit to start, GPU without the last steps, these and the return, copy out

    void predict(const float *in, float *b, float *l, float *d) {
        start(arena(0), in);
        collect(arena(0), b, l, d);
    }
    // Several photos go through the network in step, so that a barrier comes after the work of all of them, and while one such
    // group is on the GPU the processor prepares the next, in other arenas
    void predict_many(int n, const float *in, float *b, float *l, float *d) {
        const size_t photoSize = 3 * SIDE * SIDE;
        if (n == 1) return predict(in, b, l, d);
        id<MTLCommandBuffer> under[GROUPS] = {};
        auto get = [&](int g) {
            id<MTLCommandBuffer> c = under[g % GROUPS];
            if (!c) return;
            under[g % GROUPS] = nil;
            try { finish(c); }
            catch (...) { for (auto other : under) [other waitUntilCompleted]; throw; } // they still use their arenas
            for (int k = g * GROUP; k < std::min(n, (g + 1) * GROUP); k++) take(arena(k % (GROUP * GROUPS)), b + k * ROWS * 4, l + k * ROWS * 4, d + k * ROWS * 2);
        };
        const int groups = (n + GROUP - 1) / GROUP;
        for (int g = 0; g < groups; g++) {
            if (g >= GROUPS) get(g - GROUPS);
            const int first = g * GROUP, last = std::min(n, first + GROUP);
            for (int k = first; k < last; k++) memcpy((uint8_t *)arena(k % (GROUP * GROUPS)).scratch.contents + photo.offset, in + k * photoSize, photoSize * 4);
            id<MTLCommandBuffer> commands = [queue commandBufferWithUnretainedReferences];
            id<MTLComputeCommandEncoder> encoder = [commands computeCommandEncoderWithDispatchType:MTLDispatchTypeConcurrent];
            for (auto &s : steps) {
                if (s.barrier) [encoder memoryBarrierWithScope:MTLBarrierScopeBuffers];
                for (int k = first; k < last; k++) encode(encoder, s, arena(k % (GROUP * GROUPS)).scratch, true);
            }
            [encoder endEncoding];
            [commands commit];
            under[g % GROUPS] = commands;
        }
        for (int g = std::max(0, groups - GROUPS); g < groups; g++) get(g);
    }

    // Prints the GPU time of each kind of step, ten runs in a row of it with barriers. The clock of the GPU wanders with the
    // load on the machine, so each measurement lies between two of a reference, and what counts is the median ratio to it.
    // $ONLY_TIMES: 1 for all, or names with commas between. $BATCH_TIMES: as they run in batches.
    void profile() {
        int lock = open((std::string(getenv("HOME")) + "/.cache/beaker-perf/gpu.lock").c_str(), O_RDWR);
        flock(lock, LOCK_EX);
        const bool batch = getenv("BATCH_TIMES"); // of four photos in step, divided by four
        auto put = [&](id<MTLComputeCommandEncoder> encoder, const Step &s) {
            for (int k = 0; k < (batch && s.name != "reference" ? GROUP : 1); k++) encode(encoder, s, arena(k).scratch, batch && s.name != "reference");
        };
        auto time = [&](const Step *s) {
            id<MTLCommandBuffer> commands = [queue commandBufferWithUnretainedReferences];
            id<MTLComputeCommandEncoder> encoder = [commands computeCommandEncoderWithDispatchType:MTLDispatchTypeConcurrent];
            if (s) for (int k = 0; k < 10; k++) { put(encoder, *s); [encoder memoryBarrierWithScope:MTLBarrierScopeBuffers]; }
            else for (auto &s : steps) { if (s.barrier) [encoder memoryBarrierWithScope:MTLBarrierScopeBuffers]; put(encoder, s); }
            [encoder endEncoding];
            [commands commit];
            finish(commands);
            return (commands.GPUEndTime - commands.GPUStartTime) * (s ? 1e5 : 1e6);
        };
        struct Kind { const Step *step; int n; std::vector<double> ratios; };
        std::map<std::string, Kind> kinds;
        std::vector<std::string> order;
        steps.reserve(steps.size() + 1);
        for (auto &s : steps) { if (!kinds.count(s.name)) kinds[s.name] = {&s, 0, {}}, order.push_back(s.name); kinds[s.name].n++; }
        step("reference", "reference", {out({1, 0}, 1), out({1, 2 << 20}, 1), out({1, 4 << 20}, 1)}, MTLSizeMake(24, 41, 1), 32);
        Step plain = steps.back();
        plain.pipeline = [device newComputePipelineStateWithFunction:[library newFunctionWithName:@"reference"] error:nil];
        steps.pop_back();
        const Step *reference = &plain;
        kinds["(all)"] = {nullptr, 1, {}}, order.push_back("(all)");
        double best = 1e9;
        const std::string only = std::string(",") + (getenv("ONLY_TIMES") ?: "") + ",";
        for (int r = 0; r < 80; r++) {
            for (auto &[name, k] : kinds) {
                if (only != ",1," && only.find("," + name + ",") == std::string::npos) continue;
                double before = time(reference), t = time(k.step), after = time(reference);
                best = std::min({best, before, after});
                if (std::max(before, after) < 1.15 * std::min(before, after)) k.ratios.push_back(2 * t / (before + after));
            }
            usleep(1000);
        }
        fprintf(stderr, "times as if the reference took 29.5 us; its best now is %.1f us\n", best);
        double sum = 0;
        for (auto &n : order) {
            Kind &k = kinds[n];
            if (k.ratios.empty()) continue;
            std::sort(k.ratios.begin(), k.ratios.end());
            double t = k.ratios[k.ratios.size() / 2] * 29.5 / (batch ? GROUP : 1); // what the reference takes at the full clock
            if (k.step) sum += t * k.n;
            else fprintf(stderr, "%-18s        sum of the above     %7.1f us, %ld barriers\n", "", sum, std::count_if(steps.begin(), steps.end(), [](auto &s) { return s.barrier; }));
            fprintf(stderr, "%-18s x %2d  %7.2f us each  %7.1f us\n", n.c_str(), k.n, t, t * k.n);
        }
        flock(lock, LOCK_UN);
        close(lock);
    }
};

template <class F> static int guarded(F f) {
    @autoreleasepool {
        try { f(); return 0; }
        catch (const std::exception &e) { fprintf(stderr, "detect: %s\n", e.what()); return 1; }
    }
}

extern "C" {
void *detect_open(const char *onnx) {
    Engine *e = nullptr;
    guarded([&] { e = new Engine(onnx); });
    return e;
}
int detect_predict(void *engine, const float *photo, float *boxes, float *logits, float *directions) {
    return guarded([&] { ((Engine *)engine)->predict(photo, boxes, logits, directions); });
}
int detect_predict_many(void *engine, int n, const float *photos, float *boxes, float *logits, float *directions) {
    return guarded([&] { ((Engine *)engine)->predict_many(n, photos, boxes, logits, directions); });
}
void detect_close(void *engine) { delete (Engine *)engine; }

// For study only: the values of a tensor of the ONNX file (a "+" marks grids with the channels last), and times
long detect_stage(void *engine, const char *name, float *to) {
    auto *e = (Engine *)engine;
    Floats v = e->stages.at(name)((const uint8_t *)e->arena(0).scratch.contents);
    if (to) std::copy(v.begin(), v.end(), to);
    return v.size();
}
const char *detect_stages(void *engine) {
    static std::string all;
    all.clear();
    for (auto &[name, _] : ((Engine *)engine)->stages) all += name + "\n";
    return all.c_str();
}
void detect_times(void *engine, double *us) { for (int k = 0; k < 6; k++) us[k] = ((Engine *)engine)->times[k] * 1e6; }
void detect_profile(void *engine) { guarded([&] { ((Engine *)engine)->profile(); }); }
}
