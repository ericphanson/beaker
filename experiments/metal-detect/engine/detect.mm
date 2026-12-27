// The detector on the GPU, by hand. See engine.h of the harness for the four functions.
#import <Foundation/Foundation.h>
#import <Metal/Metal.h>
#include <functional>
#include <map>
extern "C" {
#include "../harness/engine.h"
}
#include "onnx.hpp"
#include "build/shaders.h"

using Buffer = id<MTLBuffer>;
static const int GRID = 36, PLACES = GRID * GRID, TOKENS = 1300;

struct Step { id<MTLComputePipelineState> pipeline; std::vector<Buffer> buffers; std::vector<uint8_t> constants; MTLSize size, group; NSUInteger scratch; };

struct Engine {
    id<MTLDevice> device = MTLCreateSystemDefaultDevice();
    id<MTLCommandQueue> queue = [device newCommandQueue];
    id<MTLLibrary> library;
    Onnx onnx;
    std::vector<Step> steps;
    std::map<std::string, Buffer> named; // for comparisons with ONNX Runtime
    std::map<std::string, id<MTLComputePipelineState>> pipelines;
    Buffer photo, boxes, logits, directions;

    Buffer room(size_t floats) { return [device newBufferWithLength:floats * 4 options:MTLResourceStorageModeShared]; }
    Buffer keep(const Floats &v) { return [device newBufferWithBytes:v.data() length:v.size() * 4 options:MTLResourceStorageModeShared]; }
    id<MTLComputePipelineState> pipeline(const char *name) {
        auto &p = pipelines[name];
        if (!p) {
            NSError *error = nil;
            p = [device newComputePipelineStateWithFunction:[library newFunctionWithName:@(name)] error:&error];
            if (!p) throw std::runtime_error(error.description.UTF8String);
        }
        return p;
    }
    template <class T> void step(const char *kernel, std::vector<Buffer> buffers, T constants, MTLSize size, MTLSize group = {0, 0, 0}, NSUInteger scratch = 0) {
        auto *c = (const uint8_t *)&constants;
        steps.push_back({pipeline(kernel), buffers, {c, c + sizeof constants}, size, group, scratch});
    }

    // Weights of a matrix product: K x N in the file, N x K here
    Buffer matrix(const std::string &node, int K, int N, bool turned = false) {
        Floats w = onnx.of(node), t(w.size());
        if (w.size() != size_t(K) * N) throw std::runtime_error("unexpected size of " + node);
        if (turned) return keep(w);
        for (int k = 0; k < K; k++) for (int n = 0; n < N; n++) t[n * K + k] = w[k * N + n];
        return keep(t);
    }
    Buffer dense(Buffer in, const std::string &name, int M, int K, int N, bool relu = false, std::string sum = "") {
        Buffer out = room(M * N);
        struct { int M, N, K, act, biasRows, from, to; } p = {M, N, K, relu ? 2 : 0, 0, 0, 0};
        step("dense", {in, matrix(name + "/MatMul_output_0", K, N), keep(onnx.of(sum.empty() ? name + "/Add_output_0" : sum)), out}, p, MTLSizeMake(N, M, 1));
        return out;
    }
    Buffer norm(Buffer in, const Floats &w, const Floats &b, int M, int C, float eps, bool silu = false) {
        Buffer out = room(M * C);
        struct { int C; float eps; int silu; } p = {C, eps, silu};
        step("norm", {in, keep(w), keep(b), out}, p, MTLSizeMake(M, 1, 1));
        return out;
    }
    Buffer norm(Buffer in, const std::string &name, int M, int C, float eps) { return norm(in, onnx.values(name + ".weight"), onnx.values(name + ".bias"), M, C, eps); }
    Buffer add(Buffer a, Buffer b, int M, int C, Buffer scale = nil) {
        Buffer out = room(M * C);
        struct { int C, scaled; } p = {C, scale != nil};
        step("add", {a, b, scale ?: a, out}, p, MTLSizeMake(C, M, 1));
        return out;
    }
    Buffer attend(Buffer q, Buffer k, Buffer v, int M, int T, int heads, int D) {
        Buffer out = room(M * heads * D);
        struct { int T, heads, D; } p = {T, heads, D};
        step("attend", {q, k, v, out}, p, MTLSizeMake(heads * 32, M, 1), MTLSizeMake(32, 1, 1), (T * 4 + 15) / 16 * 16);
        return out;
    }

    void build() {
        const std::string B = "/backbone/backbone.0/encoder/encoder/", b = "backbone.0.encoder.encoder.";
        photo = room(3 * SIDE * SIDE);
        // Patches; the bias of each token holds its position too
        Buffer cut = room(TOKENS * 768), x = room(TOKENS * 384);
        step("patches", {photo, cut}, 0, MTLSizeMake(SIDE, SIDE, 1));
        Floats places = onnx.values(b + "embeddings.position_embeddings"), first = onnx.values(b + "embeddings.cls_token");
        Floats bias = onnx.values(b + "embeddings.patch_embeddings.projection.bias"), table(TOKENS * 384);
        for (int t = 0; t < TOKENS; t++) {
            int w = t / 325, k = t % 325 - 1, at = k < 0 ? 0 : 1 + (w / 2 * 18 + k / 18) * GRID + w % 2 * 18 + k % 18;
            for (int c = 0; c < 384; c++) table[t * 384 + c] = places[at * 384 + c] + (k < 0 ? first : bias)[c];
        }
        struct { int M, N, K, act, biasRows, from, to; } p = {TOKENS, 384, 768, 0, 1, 0, 0};
        step("dense", {cut, keep(onnx.values(b + "embeddings.patch_embeddings.projection.weight")), keep(table), x}, p, MTLSizeMake(384, TOKENS, 1));
        named[B + "embeddings/Concat_1_output_0"] = x;

        Buffer features = room(PLACES * 1536);
        for (int l = 0, f = 0; l < 12; l++) {
            const std::string L = B + "encoder/layer." + std::to_string(l) + "/", w = b + "encoder.layer." + std::to_string(l) + ".", A = L + "attention/attention/";
            Buffer n = norm(x, w + "norm1", TOKENS, 384, 1e-6);
            Buffer q = dense(n, A + "query", TOKENS, 384, 384), k = dense(n, A + "key", TOKENS, 384, 384), v = dense(n, A + "value", TOKENS, 384, 384);
            Buffer a = attend(q, k, v, TOKENS, l == 3 || l == 6 || l == 9 ? 1300 : 325, 6, 64);
            named[A + "Reshape_3_output_0"] = a;
            x = add(x, dense(a, L + "attention/output/dense", TOKENS, 384, 384), TOKENS, 384, keep(onnx.values(w + "layer_scale1.lambda1")));
            Buffer m = dense(norm(x, w + "norm2", TOKENS, 384, 1e-6), L + "mlp/fc1", TOKENS, 384, 1536);
            step("gelu", {m}, 0, MTLSizeMake(TOKENS * 1536, 1, 1));
            x = add(x, dense(m, L + "mlp/fc2", TOKENS, 1536, 384), TOKENS, 384, keep(onnx.values(w + "layer_scale2.lambda1")));
            named[L + "Add_1_output_0"] = x;
            if (l % 3 == 2) step("place", {norm(x, b + "layernorm", TOKENS, 384, 1e-6), features}, f++, MTLSizeMake(GRID, GRID, 384));
        }

        // Projector
        const std::string P = "/backbone/backbone.0/projector/stages.0/";
        Buffer zero = keep(Floats(256));
        auto smooth = [&](Buffer in, const std::string &name, int C) {
            Buffer out = norm(in, onnx.of(name + "/bn/Mul_output_0"), onnx.of(name + "/bn/Add_1_output_0"), PLACES, C, 1e-6, true);
            named[name + "/act/Mul_output_0+"] = out;
            return out;
        };
        auto point = [&](Buffer in, const std::string &name, int K, int N) {
            Buffer out = room(PLACES * N);
            struct { int M, N, K, act, biasRows, from, to; } p = {PLACES, N, K, 0, 0, 0, 0};
            step("dense", {in, matrix(name + "/conv/Conv_output_0", K, N, true), zero, out}, p, MTLSizeMake(N, PLACES, 1));
            return smooth(out, name, N);
        };
        struct Copy { int C, from, fromC, to, toC; };
        Buffer first256 = point(features, P + "stages.0.0/cv1", 1536, 256), all = room(PLACES * 640), y = room(PLACES * 128);
        step("copy", {first256, all}, Copy{256, 0, 256, 0, 640}, MTLSizeMake(256, PLACES, 1));
        step("copy", {first256, y}, Copy{128, 128, 256, 0, 128}, MTLSizeMake(128, PLACES, 1));
        for (int l = 0; l < 3; l++) {
            for (const char *part : {"/cv1", "/cv2"}) {
                std::string name = P + "stages.0.0/m." + std::to_string(l) + part;
                Floats w = onnx.of(name + "/conv/Conv_output_0"), t(w.size());
                for (int o = 0; o < 128; o++) for (int i = 0; i < 128; i++) for (int s = 0; s < 9; s++) t[(o * 9 + s) * 128 + i] = w[(o * 128 + i) * 9 + s];
                Buffer out = room(PLACES * 128);
                step("conv", {y, keep(t), out}, 0, MTLSizeMake(GRID, GRID, 128));
                y = smooth(out, name, 128);
            }
            step("copy", {y, all}, Copy{128, 0, 128, 256 + 128 * l, 640}, MTLSizeMake(128, PLACES, 1));
        }
        Buffer memory = norm(point(all, P + "stages.0.0/cv2", 640, 256), onnx.of(P + "stages.0.1/Mul_output_0"), onnx.of(P + "stages.0.1/Add_1_output_0"), PLACES, 256, 1e-6);
        named[P + "stages.0.1/Add_1_output_0+"] = memory;

        // The 300 queries
        const std::string T = "/transformer/", t = "transformer.";
        Buffer e = norm(dense(memory, T + "enc_output.0", PLACES, 256, 256), t + "enc_output_norm.0", PLACES, 256, 1e-5);
        Buffer scores = dense(e, T + "enc_out_class_embed.0", PLACES, 256, 4);
        Buffer deltas = dense(dense(dense(e, T + "enc_out_bbox_embed.0/layers.0", PLACES, 256, 256, true), T + "enc_out_bbox_embed.0/layers.1", PLACES, 256, 256, true), T + "enc_out_bbox_embed.0/layers.2", PLACES, 256, 4);
        Buffer refs = room(ROWS * 4), waves = room(ROWS * 512);
        step("choose", {scores, deltas, keep(onnx.values("onnx::Expand_4815")), refs}, 0, MTLSizeMake(PLACES, 1, 1));
        named[T + "Concat_10_output_0"] = refs;
        step("waves", {refs, waves, keep(onnx.values(T + "decoder/Constant_7_output_0"))}, 0, MTLSizeMake(512, ROWS, 1));
        Buffer position = dense(dense(waves, T + "decoder/ref_point_head/layers.0", ROWS, 512, 256, true), T + "decoder/ref_point_head/layers.1", ROWS, 256, 256);
        named[T + "decoder/ref_point_head/layers.1/Add_output_0"] = position;

        // Decoder
        x = keep(onnx.values("onnx::Expand_4797"));
        for (int l = 0; l < 4; l++) {
            const std::string D = T + "decoder/layers." + std::to_string(l) + "/", d = t + "decoder.layers." + std::to_string(l) + ".", S = D + "self_attn/", C = D + "cross_attn/";
            auto part = [&](Buffer in, const std::string &matmul, const std::string &bias) {
                Buffer out = room(ROWS * 256);
                struct { int M, N, K, act, biasRows, from, to; } p = {ROWS, 256, 256, 0, 0, 0, 0};
                step("dense", {in, matrix(S + matmul + "_output_0", 256, 256), keep(onnx.of(S + bias + "_output_0")), out}, p, MTLSizeMake(256, ROWS, 1));
                return out;
            };
            Buffer xp = add(x, position, ROWS, 256), a = attend(part(xp, "MatMul", "Add"), part(xp, "MatMul_1", "Add_1"), part(x, "MatMul_2", "Add_2"), ROWS, ROWS, 8, 32), o = room(ROWS * 256);
            struct { int M, N, K, act, biasRows, from, to; } p = {ROWS, 256, 256, 0, 0, 0, 0};
            step("dense", {a, keep(onnx.values(d + "self_attn.out_proj.weight")), keep(onnx.values(d + "self_attn.out_proj.bias")), o}, p, MTLSizeMake(256, ROWS, 1));
            x = norm(add(x, o, ROWS, 256), d + "norm1", ROWS, 256, 1e-5);
            named[D + "norm1/LayerNormalization_output_0"] = x;
            Buffer q = add(x, position, ROWS, 256), seen = room(ROWS * 256);
            step("look", {dense(memory, C + "value_proj", PLACES, 256, 256), dense(q, C + "sampling_offsets", ROWS, 256, 64), dense(q, C + "attention_weights", ROWS, 256, 32), refs, seen}, 0, MTLSizeMake(256, ROWS, 1));
            named[C + "Transpose_3_output_0"] = seen;
            x = norm(add(x, dense(seen, C + "output_proj", ROWS, 256, 256), ROWS, 256), d + "norm2", ROWS, 256, 1e-5);
            x = norm(add(x, dense(dense(x, D + "linear1", ROWS, 256, 2048, true), D + "linear2", ROWS, 2048, 256), ROWS, 256), d + "norm3", ROWS, 256, 1e-5);
            named[D + "norm3/LayerNormalization_output_0"] = x;
        }
        x = norm(x, t + "decoder.norm", ROWS, 256, 1e-5);
        logits = dense(x, "/class_embed", ROWS, 256, 4, false, "logits");
        directions = dense(dense(dense(x, "/orient_embed/layers.0", ROWS, 256, 256, true), "/orient_embed/layers.1", ROWS, 256, 256, true), "/orient_embed/layers.2", ROWS, 256, 2, false, "directions");
        Buffer moves = dense(dense(dense(x, "/bbox_embed/layers.0", ROWS, 256, 256, true), "/bbox_embed/layers.1", ROWS, 256, 256, true), "/bbox_embed/layers.2", ROWS, 256, 4);
        boxes = room(ROWS * 4);
        step("finish", {refs, moves, boxes}, 0, MTLSizeMake(ROWS, 1, 1));
        named["boxes"] = boxes, named["logits"] = logits, named["directions"] = directions;
    }

    explicit Engine(const char *path) : onnx(path) {
        NSError *error = nil;
        MTLCompileOptions *options = [MTLCompileOptions new];
        options.languageVersion = MTLLanguageVersion4_0;
        library = [device newLibraryWithSource:[[NSString alloc] initWithBytes:shaders_metal length:shaders_metal_len encoding:NSUTF8StringEncoding] options:options error:&error];
        if (!library) throw std::runtime_error(error.description.UTF8String);
        build();
    }

    void run() {
        id<MTLCommandBuffer> commands = [queue commandBuffer];
        id<MTLComputeCommandEncoder> encoder = [commands computeCommandEncoder];
        for (auto &s : steps) {
            [encoder setComputePipelineState:s.pipeline];
            for (size_t k = 0; k < s.buffers.size(); k++) [encoder setBuffer:s.buffers[k] offset:0 atIndex:k];
            [encoder setBytes:s.constants.data() length:s.constants.size() atIndex:s.buffers.size()];
            if (s.scratch) [encoder setThreadgroupMemoryLength:s.scratch atIndex:0];
            if (s.group.width) [encoder dispatchThreads:s.size threadsPerThreadgroup:s.group];
            else [encoder dispatchThreads:s.size threadsPerThreadgroup:MTLSizeMake(MIN(s.size.width, 32), MIN(s.size.height, 8), 1)];
        }
        [encoder endEncoding];
        [commands commit];
        [commands waitUntilCompleted];
        if (commands.error) throw std::runtime_error(commands.error.description.UTF8String);
        if (getenv("DETECT_TIMES")) fprintf(stderr, "gpu %.3f ms\n", (commands.GPUEndTime - commands.GPUStartTime) * 1e3);
    }

    void predict(const float *in, float *b, float *l, float *d) {
        memcpy(photo.contents, in, photo.length);
        run();
        memcpy(b, boxes.contents, ROWS * 16), memcpy(l, logits.contents, ROWS * 16), memcpy(d, directions.contents, ROWS * 8);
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
    return guarded([&] {
        for (int k = 0; k < n; k++) ((Engine *)engine)->predict(photos + size_t(k) * 3 * SIDE * SIDE, boxes + k * ROWS * 4, logits + k * ROWS * 4, directions + k * ROWS * 2);
    });
}
void detect_close(void *engine) { delete (Engine *)engine; }
// For comparisons stage by stage: the buffer that holds this tensor of the ONNX file, or null. A "+" marks places last.
const float *detect_stage(void *engine, const char *name, long *floats) {
    auto &named = ((Engine *)engine)->named;
    auto at = named.find(name);
    if (at == named.end()) return nullptr;
    *floats = at->second.length / 4;
    return (const float *)at->second.contents;
}
const char *detect_stages(void *engine) {
    static std::string all;
    all.clear();
    for (auto &[name, _] : ((Engine *)engine)->named) all += name + "\n";
    return all.c_str();
}
}
