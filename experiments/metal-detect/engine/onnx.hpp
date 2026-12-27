// Reads the weights out of the released ONNX file: just enough of protobuf, and the ways that file stores tensors.
#pragma once
#include <cstdint>
#include <cstring>
#include <fcntl.h>
#include <stdexcept>
#include <string>
#include <string_view>
#include <sys/mman.h>
#include <sys/stat.h>
#include <unistd.h>
#include <unordered_map>
#include <vector>

using Floats = std::vector<float>;

struct Mapped {
    const uint8_t *data = nullptr;
    size_t size = 0;
    explicit Mapped(const std::string &path) {
        int file = open(path.c_str(), O_RDONLY);
        if (file < 0) return;
        struct stat s;
        fstat(file, &s);
        void *at = mmap(nullptr, s.st_size, PROT_READ, MAP_PRIVATE, file, 0);
        close(file);
        if (at != MAP_FAILED) data = (const uint8_t *)at, size = s.st_size;
    }
    ~Mapped() { if (data) munmap((void *)data, size); }
    Mapped(const Mapped &) = delete;
};

class Onnx {
    struct Tensor { int type = 0; std::vector<int64_t> dims; std::string_view raw; };
    struct Node { std::string op; std::vector<std::string> in; };
    Mapped file;
    std::unordered_map<std::string, Tensor> tensors;
    std::unordered_map<std::string, Node> nodes; // by the name of their first output

    // Calls f(field, number, bytes) for each field of a message
    template <class F> static void fields(std::string_view m, F f) {
        size_t at = 0;
        auto varint = [&] {
            uint64_t v = 0;
            for (int shift = 0;; shift += 7) {
                if (at >= m.size() || shift > 63) throw std::runtime_error("not an ONNX file");
                uint8_t b = m[at++];
                v |= uint64_t(b & 127) << shift;
                if (b < 128) return v;
            }
        };
        while (at < m.size()) {
            uint64_t key = varint(), number = 0;
            std::string_view bytes;
            switch (key & 7) {
                case 0: number = varint(); break;
                case 1: bytes = m.substr(at, 8), at += 8; break;
                case 5: bytes = m.substr(at, 4), at += 4; break;
                case 2: number = varint(), bytes = m.substr(at, number), at += number; break;
                default: throw std::runtime_error("not an ONNX file");
            }
            f(int(key >> 3), number, bytes);
        }
    }
    static Tensor tensor(std::string_view m, std::string *name) {
        Tensor t;
        fields(m, [&](int field, uint64_t number, std::string_view bytes) {
            if (field == 1 && bytes.empty()) t.dims.push_back(number);
            else if (field == 1) {
                uint64_t v = 0; int shift = 0;
                for (uint8_t b : bytes) { v |= uint64_t(b & 127) << shift; shift += 7; if (b < 128) t.dims.push_back(v), v = 0, shift = 0; }
            }
            else if (field == 2) t.type = int(number);
            else if (field == 8 && name) *name = bytes;
            else if (field == 9) t.raw = bytes;
        });
        return t;
    }

public:
    explicit Onnx(const std::string &path) : file(path) {
        if (!file.data) throw std::runtime_error("cannot read " + path);
        fields({(const char *)file.data, file.size}, [&](int field, uint64_t, std::string_view graph) {
            if (field != 7) return;
            fields(graph, [&](int field, uint64_t, std::string_view m) {
                if (field == 5) {
                    std::string name;
                    Tensor t = tensor(m, &name);
                    tensors[name] = t;
                } else if (field == 1) {
                    Node n;
                    std::string out;
                    std::string_view value;
                    fields(m, [&](int field, uint64_t, std::string_view bytes) {
                        if (field == 1) n.in.emplace_back(bytes);
                        else if (field == 2 && out.empty()) out = bytes;
                        else if (field == 4) n.op = bytes;
                        else if (field == 5) fields(bytes, [&](int field, uint64_t, std::string_view b) { if (field == 5) value = b; });
                    });
                    if (n.op == "Constant") { if (!value.empty()) tensors[out] = tensor(value, nullptr); }
                    else nodes[out] = n;
                }
            });
        });
    }

    // A constant in 32 bits. The file keeps most of them as 8 bits times a scale.
    Floats values(const std::string &name, std::vector<int64_t> *dims = nullptr) const {
        if (auto t = tensors.find(name); t != tensors.end()) {
            const Tensor &x = t->second;
            if (dims) *dims = x.dims;
            size_t n = 1;
            for (auto d : x.dims) n *= d;
            Floats v(n);
            size_t width = x.type == 1 ? 4 : x.type == 10 ? 2 : x.type == 3 ? 1 : 0;
            if (!width || x.raw.size() != n * width) throw std::runtime_error("unexpected tensor " + name);
            if (x.type == 1) memcpy(v.data(), x.raw.data(), n * 4);
            else if (x.type == 10) for (size_t k = 0; k < n; k++) { _Float16 h; memcpy(&h, x.raw.data() + 2 * k, 2); v[k] = h; }
            else for (size_t k = 0; k < n; k++) v[k] = int8_t(x.raw[k]);
            return v;
        }
        auto n = nodes.find(name);
        if (n == nodes.end()) throw std::runtime_error("no constant " + name);
        if (n->second.op == "Cast") return values(n->second.in[0], dims);
        if (n->second.op != "Mul") throw std::runtime_error("not a constant: " + name);
        std::vector<int64_t> d, ds;
        Floats v = values(n->second.in[0], &d), s = values(n->second.in[1], &ds);
        if (d.size() != ds.size()) throw std::runtime_error("unexpected scale of " + name);
        for (size_t k = 0; k < v.size(); k++) {
            size_t rest = k, at = 0, step = 1;
            for (size_t a = d.size(); a-- > 0; rest /= d[a], step *= ds[a]) at += (ds[a] == 1 ? 0 : rest % d[a]) * step;
            v[k] *= s[at];
        }
        if (dims) *dims = d;
        return v;
    }
    // The constant input of the node with this output
    Floats of(const std::string &output, std::vector<int64_t> *dims = nullptr) const {
        auto n = nodes.find(output);
        if (n == nodes.end()) throw std::runtime_error("no node " + output);
        for (auto &in : n->second.in) {
            if (tensors.count(in)) return values(in, dims);
            auto m = nodes.find(in);
            if (m != nodes.end() && m->second.op == "Mul" && tensors.count(m->second.in[1]) && m->second.in[1].ends_with(".scale")) return values(in, dims);
            if (m != nodes.end() && m->second.op == "Cast" && tensors.count(m->second.in[0])) return values(in, dims);
        }
        throw std::runtime_error("no constant input: " + output);
    }
};
