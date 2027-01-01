#include "accel/weights.h"
#include "accel/lend.h"
#include "ggml-alloc.h"
#include "math/tiles.h"
#include "model/formats.h"
#include <algorithm>
#include <atomic>
#include <cstring>
#include <thread>

namespace tridrake {
namespace {

constexpr const char* NGRAM_CONV = "blk.1.ple_conv1d.weight";

// The library's HTP_TENSOR_TILED: set once a weight's buffer holds tiles, whether it made them or we did (npu/device.cpp sets the same bit).
constexpr uintptr_t TILED = 2;
// HTP_TENSOR_LOWERED_F16: the library turned this F32 weight into F16 in place, so the buffer holds half as many bytes
constexpr uintptr_t LOWERED_F16 = 16;

// DeltaNet's input product gives queries, keys, values and a gate in one row. The NPU library joins the convolution with its history only if
// its input is a whole tensor, so the gate's rows become a weight of their own.
constexpr const char *QKV_GATE = "attn_qkv_gate.weight", *QKV = "attn_qkv.weight", *GATE = "attn_gate.weight";
constexpr int QKV_ROWS = 8192;

bool ends_with(const std::string& s, const char* end) {
    const size_t n = strlen(end);
    return s.size() >= n && !s.compare(s.size() - n, n, end);
}

// norms of all four streams, stored as one row
bool per_stream(const std::string& name) {
    return ends_with(name, "hc_attn_norm.weight") || ends_with(name, "hc_ffn_norm.weight") ||
           ends_with(name, "hc_norm.weight") || name.find(".ple_norm_") != std::string::npos;
}

// The NPU library would make the tiles one tensor after the other on one thread at their first use, which takes 30 s for the experts.
// Here every expert is converted straight from the file, on many threads.
bool make_tiles(const Model& M, ggml_tensor* t, ggml_type type, const uint8_t* file, bool pairs) {
    const int inputs = (int) t->ne[0], rows = (int) t->ne[1], count = (int) t->ne[2];
    const size_t row = ggml_row_size(type, inputs), strip = tile_bytes(t->type) * (inputs / 32);
    std::atomic<int> next{0};
    std::atomic<bool> good{true};
    std::vector<std::thread> th;
    for (int k = 0; k < 12; ++k)
        th.emplace_back([&] {
            std::vector<uint8_t> from(rows * row);
            for (int x; (x = next++) < count;) {
                if (!M.read(file + x * from.size(), from.size(), from.data())) good = false;
                uint8_t* to = (uint8_t*) t->data + size_t(x) * (rows / 32) * strip;
                for (int r = 0; r < rows; r += 32, to += strip) {
                    pack_strip(type, &from[r * row], row, inputs, to, t->type);
                    if (pairs) pair_up(to, inputs / 32);
                }
            }
        });
    for (auto& x : th) x.join();
    return good;
}

// the 4-bit formats outside the experts (model/formats.h)
bool four_bits(ggml_type t) {
    return t == GGML_TYPE_Q4_0 || t == GGML_TYPE_Q4_1;
}

// Whether a 4-bit matrix has to become Q8_0 because one of its companions is that already. attn_qkv_gate does not follow ssm_beta_alpha, which is 200 times
// smaller: for that one the writer has a program of its own (beta_alpha in writer.cl).
bool must_widen(const Model& M, const std::string& name) {
    static constexpr const char *Q = "attn_q.weight", *K = "attn_k.weight", *V = "attn_v.weight",
                                *UP = "ffn_up_shexp.weight", *SHARED_GATE = "ffn_gate_shexp.weight";
    static const std::pair<const char*, std::vector<const char*>> FOLLOWS[] = {
        {Q, {K, V}},         {K, {Q, V}},         {V, {Q, K}}, {"ssm_beta_alpha.weight", {QKV_GATE}},
        {UP, {SHARED_GATE}}, {SHARED_GATE, {UP}},
    };
    for (const auto& [mine, others] : FOLLOWS)
        if (ends_with(name, mine)) {
            const std::string layer = name.substr(0, name.size() - strlen(mine));
            for (const char* other : others)
                if (!four_bits(M.tensor(layer + other).first->type)) return true;
        }
    return false;
}

// Runs fn(k) for k in [0, n) on the machine's fast cores. A refill packs 0.45 GiB, and one thread does that at about 2.4 GiB a second.
template <typename F>
void in_parallel(int n, F&& fn) {
    const int threads = std::min<int>(12, std::max(1, n));
    std::atomic<int> next{0};
    std::vector<std::thread> th;
    th.reserve(size_t(threads));
    for (int t = 0; t < threads; ++t)
        th.emplace_back([&] {
            for (int k; (k = next++) < n;) fn(k);
        });
    for (std::thread& t : th) t.join();
}

void make_tiles(ggml_tensor* t, ggml_type type, const uint8_t* rows, const Device& device, bool pairs) {
    const size_t row = ggml_row_size(type, t->ne[0]), strip = tile_bytes(t->type) * (t->ne[0] / 32);
    const int64_t ne1 = t->ne[1];
    in_parallel(int((ne1 + 31) / 32), [&](int k) {
        const int64_t r = int64_t(k) * 32;
        uint8_t* const to = (uint8_t*) t->data + r / 32 * strip;
        if (r + 32 <= ne1) {
            pack_strip(type, rows + r * row, row, (int) t->ne[0], to, t->type);
        } else { // the last strip is short: the library fills the missing rows with zeros, so this does too
            std::vector<uint8_t> tail(row * 32, 0);
            memcpy(tail.data(), rows + r * row, size_t(ne1 - r) * row);
            pack_strip(type, tail.data(), row, (int) t->ne[0], to, t->type);
        }
        if (pairs) pair_up(to, int(t->ne[0] / 32));
    });
    if (device.tiled) device.tiled(t);
}

// The library's tiled layout for a float weight: a tile is 32 rows by 32 columns, the columns are taken in pairs, and every value is f16.
// This is repack_float_to_f16_tiled() in ggml-hexagon/htp-repack.cpp, so that a weight can be written again after the library has tiled it.
void tile_floats(ggml_tensor* t, ggml_type type, const uint8_t* rows, const Device& device) {
    const int64_t ne0 = t->ne[0], ne1 = t->ne[1];
    const size_t rb = ggml_row_size(type, ne0), tile = 2048, strip = tile * size_t(ne0 / 32);
    in_parallel(int((ne1 + 31) / 32), [&](int si) {
        const int64_t ct = si;
        for (int64_t kt = 0; kt < ne0 / 32; ++kt) {
            uint16_t* const out = (uint16_t*) ((uint8_t*) t->data + size_t(ct) * strip + size_t(kt) * tile);
            for (int cp = 0; cp < 16; ++cp)
                for (int row = 0; row < 32; ++row) {
                    const int64_t r = ct * 32 + row, c = kt * 32 + cp * 2;
                    uint16_t a = 0, b = 0;
                    if (r < ne1) {
                        const uint8_t* const p = rows + r * rb;
                        if (c < ne0) a = type == GGML_TYPE_F16 ? ((const uint16_t*) p)[c] : ggml_fp32_to_fp16(((const float*) p)[c]);
                        if (c + 1 < ne0) b = type == GGML_TYPE_F16 ? ((const uint16_t*) p)[c + 1] : ggml_fp32_to_fp16(((const float*) p)[c + 1]);
                    }
                    out[cp * 64 + row * 2 + 0] = a;
                    out[cp * 64 + row * 2 + 1] = b;
                }
        }
    });
    if (device.tiled) device.tiled(t);
}

std::vector<std::string> names_of(const Model& M, int layer) {
    const std::string prefix = "blk." + std::to_string(layer) + ".";
    std::vector<std::string> names;
    for (auto it = M.where.lower_bound(prefix); it != M.where.end() && !it->first.compare(0, prefix.size(), prefix);
         ++it)
        names.push_back(it->first);
    return names;
}

// "blk.7.attn_q.weight" under the name "blk.100.attn_q.weight", for a slot
std::function<std::string(const std::string&)> rename(int from, int to) {
    const std::string was = "blk." + std::to_string(from) + ".", now = "blk." + std::to_string(to) + ".";
    return [was, now](const std::string& name) {
        return name.compare(0, was.size(), was) ? name : now + name.substr(was.size());
    };
}

// the weights of a layer, but for the layer number in their names, with their types: two layers with the same list hold the same
// kinds of tensors, and a slot built for one can carry the other. A file may hold a tensor in another type in another layer (the
// Uncensored Q4_0 has experts in q4_1 and q4_0, attn_q in q6_K and q4_0): those are different kinds, or the slot would read the
// bytes in the wrong layout and give nan.
std::vector<std::string> kinds_of(const Model& M, int layer) {
    const std::string prefix = "blk." + std::to_string(layer) + ".";
    std::vector<std::string> v = names_of(M, layer);
    for (std::string& n : v) {
        const ggml_tensor* t = M.tensor(n).first;
        n = n.substr(prefix.size()) + " " + (t ? ggml_type_name(t->type) : "?");
    }
    return v;
}

ggml_context* room_for(size_t tensors) {
    ggml_init_params ip = {ggml_tensor_overhead() * tensors, nullptr, true};
    return ggml_init(ip);
}

} // namespace

// tiles: so many of these weights, the first ones, can be borrowed
const char* DeviceWeights::load(const Model& M, const Device& device, const std::vector<std::string>& names, int layer,
                                size_t tiles) {
    return load(M, device, names, layer, tiles, [](const std::string& name) { return name; }, layer);
}

// A layer's tensors under another layer's name, so that a graph built for `slot` reads them. Refills then put one layer after the other into
// that memory, which is mapped once (refill).
const char* DeviceWeights::slot(const Model& M, const Device& device, int from, int slot) {
    if (from < 0 || from >= N_LAYER) return "no such layer";
    if (slot < N_LAYER) return "a slot must not be a layer of the model";
    return load(M, device, names_of(M, from), slot, 0, rename(from, slot), from);
}

// as: the name under which each weight of `names` lies in by_name; source: the layer it comes from
const char* DeviceWeights::load(const Model& M, const Device& device, const std::vector<std::string>& names, int layer,
                                size_t tiles, const std::function<std::string(const std::string&)>& as, int source,
                                ggml_backend_buffer_t lent) {
    if (names.empty()) return nullptr;
    Part part{room_for(names.size() + 2), nullptr, layer};
    part.source = source;
    size_t done = 0;
    auto widens = [&](const std::string& name) {
        return device.alike && must_widen(M, name);
    };
    for (const std::string& name : names) {
        const bool lent = done++ < tiles;
        const ggml_tensor* t = M.tensor(name).first;
        const ggml_type type = ends_with(name, "_exps.weight") ? M.tiles_of(t, true)
                               : !four_bits(t->type)           ? t->type
                               : widens(name)                  ? GGML_TYPE_Q8_0
                                                               : M.tiles_of(t, false);
        if (ends_with(name, QKV_GATE)) {
            const std::string layer = name.substr(0, name.size() - strlen(QKV_GATE));
            for (bool gate : {false, true}) {
                const std::string part_name = as(layer + (gate ? GATE : QKV));
                ggml_tensor* x =
                    ggml_new_tensor_2d(part.tensors, type, t->ne[0], gate ? t->ne[1] - QKV_ROWS : QKV_ROWS);
                ggml_set_name(x, part_name.c_str());
                by_name[part_name] = x;
                part.tiles += lent;
            }
            continue;
        }
        ggml_tensor* x = name == NGRAM_CONV ? ggml_new_tensor_3d(part.tensors, GGML_TYPE_F32, 1, t->ne[1], t->ne[0])
                         : per_stream(name) ? ggml_new_tensor_2d(part.tensors, t->type, N_EMBD, N_STREAM)
                                            : ggml_new_tensor(part.tensors, type, ggml_n_dims(t), t->ne);
        if (ggml_nelements(x) != ggml_nelements(t)) {
            ggml_free(part.tensors);
            return "a weight has an unexpected shape";
        }
        ggml_set_name(x, as(name).c_str());
        by_name[as(name)] = x;
        part.tiles += lent;
    }
    if (lent) { // the caller's buffer: its tensors lie one after the other, aligned as ggml wants them
        uint8_t* const base = (uint8_t*) ggml_backend_buffer_get_base(lent);
        size_t at = 0;
        for (ggml_tensor* t = ggml_get_first_tensor(part.tensors); t; t = ggml_get_next_tensor(part.tensors, t)) {
            at = (at + GGML_MEM_ALIGN - 1) / GGML_MEM_ALIGN * GGML_MEM_ALIGN;
            if (at + ggml_nbytes(t) > ggml_backend_buffer_get_size(lent)) {
                ggml_free(part.tensors);
                return "the lent memory is too small for that layer";
            }
            ggml_backend_tensor_alloc(lent, t, base + at);
            at += ggml_nbytes(t);
        }
        part.buffer = lent;
    } else if (tiles) {
        const Lendable made = lendable(part.tensors, part.tiles, device.memory);
        part.buffer = made.buffer;
        part.lent = made.lent;
    } else
        part.buffer = ggml_backend_alloc_ctx_tensors_from_buft(part.tensors, device.memory);
    parts.push_back(part);
    if (!part.buffer) return "no memory for the weights";
    if (!lent) ggml_backend_buffer_set_usage(part.buffer, GGML_BACKEND_BUFFER_USAGE_WEIGHTS);
    bytes += ggml_backend_buffer_get_size(part.buffer);
    return fill(M, device, names, as, tiles);
}

// The tensors are there already: this only puts the weights into them. `as` says under which name each weight lies in by_name, which is the
// same name but for the layer number when one layer's weights go into another layer's tensors (refill).
const char* DeviceWeights::fill(const Model& M, const Device& device, const std::vector<std::string>& names,
                                const std::function<std::string(const std::string&)>& as, size_t tiles) {
    size_t done = 0;
    // The NPU keeps flags in a weight's extra (npu/device.cpp); the GPU keeps a pointer there, so its bits mean nothing here
    const bool flags_in_extra = device.tiled != nullptr;
    // The NPU does not know pairs. And the writer's programs exist in two forms at most: 8 bits are one already.
    auto pair = [&](ggml_tensor* x, bool expert, bool lent) {
        if (!device.paired || x->type != GGML_TYPE_Q4_0 || lent || (!expert && M.eight_bits)) return false;
        device.paired(x);
        in_pairs.insert(x);
        return true;
    };
    for (const std::string& name : names) {
        const bool lent = done++ < tiles;
        auto [t, file] = M.tensor(name);
        std::vector<uint8_t> wide;
        ggml_type type = t->type;
        size_t row = t->nb[1];
        if (four_bits(type) && device.alike && must_widen(M, name)) {
            type = GGML_TYPE_Q8_0;
            row = ggml_row_size(type, t->ne[0]);
            wide.resize(row * t->ne[1]);
            convert_rows(t->type, file, type, wide.data(), t->ne[1], (int) t->ne[0]);
            file = wide.data();
        }
        if (ends_with(name, QKV_GATE)) {
            const std::string layer = name.substr(0, name.size() - strlen(QKV_GATE));
            ggml_tensor *qkv = by_name[as(layer + QKV)], *gate = by_name[as(layer + GATE)];
            if (!qkv || !gate) return "that weight is not here";
            if (four_bits(type)) {
                make_tiles(qkv, type, file, device, pair(qkv, false, lent));
                make_tiles(gate, type, file + QKV_ROWS * row, device, pair(gate, false, lent));
                continue;
            }
            ggml_backend_tensor_set(qkv, file, 0, ggml_nbytes(qkv));
            ggml_backend_tensor_set(gate, file + ggml_nbytes(qkv), 0, ggml_nbytes(gate));
            continue;
        }
        ggml_tensor* x = by_name[as(name)];
        if (!x) return "that weight is not here";
        if (ggml_nelements(x) != ggml_nelements(t)) return "a weight has an unexpected shape";
        if (ends_with(name, "_exps.weight")) {
            if (!make_tiles(M, x, t->type, file, pair(x, true, lent))) return "the model file cannot be read";
            if (device.tiled) device.tiled(x);
            if (x->name == name) experts_here.insert(name); // not for a slot: the CPU cannot read those
        } else if (flags_in_extra && ((uintptr_t) x->extra & LOWERED_F16)) {
            // the library keeps this weight as F16 in the same buffer: a refill has to write halves, not floats
            std::vector<float> in(size_t(ggml_nelements(t)));
            to_floats(t->type, file, in.data(), (int64_t) in.size());
            std::vector<ggml_fp16_t> half(in.size());
            for (size_t i = 0; i < in.size(); ++i) half[i] = ggml_fp32_to_fp16(in[i]);
            memcpy(x->data, half.data(), half.size() * sizeof(ggml_fp16_t));
        } else if (flags_in_extra && ((uintptr_t) x->extra & TILED) && (x->type == GGML_TYPE_F32 || x->type == GGML_TYPE_F16) &&
                   x->ne[2] * x->ne[3] == 1) {
            tile_floats(x, type, file, device);
        } else if (four_bits(type) || (flags_in_extra && ((uintptr_t) x->extra & TILED) && tile_bytes(x->type))) {
            // 4-bit weights are tiled here. Any other weight the library tiles itself on its first use, and from then on its buffer holds
            // tiles: a refill has to write tiles too, or the library reads the file's layout as if it were its own (see the TILED flag)
            make_tiles(x, type, file, device, pair(x, false, lent));
        } else if (name == NGRAM_CONV) { // [tap][channel] instead of [channel][tap], so that a tap is one row
            std::vector<float> in(ggml_nelements(t)), out(in.size());
            to_floats(t->type, file, in.data(), in.size());
            for (int64_t c = 0; c < t->ne[1]; ++c)
                for (int64_t k = 0; k < t->ne[0]; ++k) out[k * t->ne[1] + c] = in[c * t->ne[0] + k];
            ggml_backend_tensor_set(x, out.data(), 0, out.size() * sizeof(float));
        } else {
            ggml_backend_tensor_set(x, file, 0, ggml_nbytes(x));
        }
    }
    return nullptr;
}

// One layer's weights into another layer's tensors, which lie where they are: no mapping, no new memory.
const char* DeviceWeights::refill(const Model& M, const Device& device, int from, int slot) {
    Part* here = nullptr;
    for (Part& p : parts)
        if (p.layer == slot) here = &p;
    if (!here) return "no such slot";
    if (here->tiles) return "a borrowed layer cannot be refilled";
    const std::vector<std::string> names = names_of(M, from);
    if (!same_kind(M, from, here->source)) return "that layer does not have the same weights as the slot";
    if (const char* s = fill(M, device, names, rename(from, slot))) return s;
    here->source = from;
    return nullptr;
}

bool DeviceWeights::same_kind(const Model& M, int a, int b) { return kinds_of(M, a) == kinds_of(M, b); }

int DeviceWeights::tell(int slot) {
    const std::string prefix = "blk." + std::to_string(slot) + ".";
    int written = 0;
    for (const auto& [name, t] : by_name) {
        if (name.compare(0, prefix.size(), prefix) || !t->data) continue;
        const size_t n = ggml_nbytes(t);
        std::vector<uint8_t> staging(n); // not t->data itself: the copy has to be a real one
        memcpy(staging.data(), t->data, n);
        ggml_backend_tensor_set(t, staging.data(), 0, n);
        ++written;
    }
    return written;
}

// The whole of a slot's memory: a layer's weights, tiled, in the layout the library left them in.
const char* DeviceWeights::slot_image(int slot, std::vector<uint8_t>& out) const {
    for (const Part& p : parts)
        if (p.layer == slot && p.buffer) {
            const size_t n = ggml_backend_buffer_get_size(p.buffer);
            out.resize(n);
            memcpy(out.data(), ggml_backend_buffer_get_base(p.buffer), n);
            return nullptr;
        }
    return "no such slot";
}

// Puts that image back with one copy: 0.49 GiB at memory speed, where repacking the layer from the file takes four times as long.
const char* DeviceWeights::refill_image(int slot, const std::vector<uint8_t>& bytes) {
    for (Part& p : parts)
        if (p.layer == slot && p.buffer) {
            const size_t n = ggml_backend_buffer_get_size(p.buffer);
            if (bytes.size() != n) return "that image is not of this slot";
            memcpy(ggml_backend_buffer_get_base(p.buffer), bytes.data(), n);
            return nullptr;
        }
    return "no such slot";
}

std::vector<std::string> DeviceWeights::differ_from(const DeviceWeights& other, int slot, int other_slot) const {
    const std::string mine = "blk." + std::to_string(slot) + ".", theirs = "blk." + std::to_string(other_slot) + ".";
    std::vector<std::string> names;
    for (const auto& [name, t] : by_name) {
        if (name.compare(0, mine.size(), mine)) continue;
        const auto it = other.by_name.find(theirs + name.substr(mine.size()));
        if (it == other.by_name.end() || ggml_nbytes(it->second) != ggml_nbytes(t) ||
            memcmp(t->ne, it->second->ne, sizeof(t->ne)) || // the same bytes in another shape are another weight
            memcmp(t->data, it->second->data, ggml_nbytes(t)))
            names.push_back(name);
    }
    return names;
}

const char* DeviceWeights::load(const Model& M, const Device& device, int from, int to, bool head, int lent) {
    for (int l = from; l < to; ++l) {
        std::vector<std::string> names = names_of(M, l);
        if (!routed) std::erase_if(names, [](const std::string& name) { return ends_with(name, "_exps.weight"); });
        const auto rest = std::stable_partition(names.begin(), names.end(), [&](const std::string& name) {
            return l < lent && (ends_with(name, "_exps.weight") ||
                                (four_bits(M.tensor(name).first->type) && !(device.alike && must_widen(M, name))));
        });
        if (const char* s = load(M, device, names, l, size_t(rest - names.begin()))) return s;
    }
    if (head && routed)
        return load(M, device,
                    {"output_hc_norm.weight", "output_hc_down.weight", "output_hc_up.weight", "output.weight"});
    return nullptr;
}

const char* DeviceWeights::load_attention(const Model& M, const Device& device, int layer) {
    std::vector<std::string> names = names_of(M, layer);
    std::erase_if(names, [](const std::string& name) {
        const auto first = name.find('.');
        const auto second = name.find('.', first + 1);
        const auto part = name.substr(second + 1); // after "blk.<l>."
        return part.rfind("attn_", 0) != 0 && part.rfind("indexer.", 0) != 0;
    });
    return load(M, device, names, layer, 0);
}

const char* DeviceWeights::borrow(const Model& M, const Device& device, const DeviceWeights& owner, int from, int to) {
    for (int l = from; l < to; ++l) {
        for (const Part& theirs : owner.parts) {
            if (theirs.layer != l || !theirs.tiles) continue;
            Part part{room_for(theirs.tiles), borrowed(device, {theirs.buffer, theirs.lent}), l};
            parts.push_back(part);
            if (!part.buffer) return "it does not take the other processor's memory";
            ggml_backend_buffer_set_usage(part.buffer, GGML_BACKEND_BUFFER_USAGE_WEIGHTS);
            bytes += ggml_backend_buffer_get_size(part.buffer);
            ggml_tensor* t = ggml_get_first_tensor(theirs.tensors);
            for (int k = 0; k < theirs.tiles; ++k, t = ggml_get_next_tensor(theirs.tensors, t)) {
                ggml_tensor* x = by_name[t->name] = twin(part.tensors, t, part.buffer);
                if (device.tiled) device.tiled(x);
            }
        }
        std::vector<std::string> names = names_of(M, l);
        std::erase_if(names, [&](const std::string& name) {
            return by_name.count(ends_with(name, QKV_GATE) ? name.substr(0, name.size() - strlen(QKV_GATE)) + QKV
                                                           : name);
        });
        if (const char* s = load(M, device, names, l)) return s;
    }
    return nullptr;
}

void DeviceWeights::give_back(int from, int to) {
    auto goes = [=](const Part& p) {
        return p.layer >= from && p.layer < to;
    };
    for (Part& p : parts) {
        if (!goes(p)) continue;
        for (ggml_tensor* t = ggml_get_first_tensor(p.tensors); t; t = ggml_get_next_tensor(p.tensors, t)) {
            by_name.erase(t->name);
            experts_here.erase(t->name);
            in_pairs.erase(t);
        }
        bytes -= ggml_backend_buffer_get_size(p.buffer);
        ggml_backend_buffer_free(p.buffer);
        ggml_free(p.tensors);
    }
    std::erase_if(parts, goes);
}

double DeviceWeights::widened_gb(const Model& M) {
    double bytes = 0;
    for (int l = 0; l < N_LAYER; ++l)
        for (const std::string& name : names_of(M, l)) {
            const ggml_tensor* t = M.tensor(name).first;
            if (!four_bits(t->type) || !must_widen(M, name)) continue;
            bytes += double(ggml_nelements(t)) *
                     (ggml_row_size(GGML_TYPE_Q8_0, 32) / 32. - tile_bytes(M.tiles_of(t, false)) / 1024.);
        }
    return bytes / 1e9;
}

std::pair<const uint8_t*, size_t> DeviceWeights::memory(int layer) const {
    for (const Part& p : parts)
        if (p.layer == layer)
            return {(const uint8_t*) ggml_backend_buffer_get_base(p.buffer), ggml_backend_buffer_get_size(p.buffer)};
    return {nullptr, 0};
}

double DeviceWeights::gib(int layer) const {
    size_t sum = 0;
    for (const Part& p : parts)
        if (p.layer == layer) sum += ggml_backend_buffer_get_size(p.buffer);
    return sum / 1073741824.;
}

void DeviceWeights::abandon() {
    parts.clear();
    release();
}

void DeviceWeights::release() {
    for (Part& p : parts) {
        if (p.buffer) ggml_backend_buffer_free(p.buffer);
        ggml_free(p.tensors);
    }
    parts.clear();
    by_name.clear();
    experts_here.clear();
    in_pairs.clear();
    bytes = 0;
}

ggml_tensor* DeviceWeights::get(const std::string& name) const {
    auto it = by_name.find(name);
    return it == by_name.end() ? nullptr : it->second;
}

ggml_tensor* DeviceWeights::get(int layer, const char* name) const {
    return get("blk." + std::to_string(layer) + "." + name);
}

std::map<std::string, Model::TilesAt> DeviceWeights::experts_in(int slot, int layer, const std::vector<uint8_t>& image) const {
    std::map<std::string, Model::TilesAt> at;
    const std::string from = "blk." + std::to_string(slot) + ".", to = "blk." + std::to_string(layer) + ".";
    for (const Part& p : parts) {
        if (p.layer != slot || !p.buffer) continue;
        const auto* const start = (const uint8_t*) ggml_backend_buffer_get_base(p.buffer);
        for (ggml_tensor* t = ggml_get_first_tensor(p.tensors); t; t = ggml_get_next_tensor(p.tensors, t)) {
            if (!ends_with(t->name, "_exps.weight")) continue;
            const size_t at_byte = size_t((const uint8_t*) t->data - start);
            if (at_byte >= image.size() || ggml_nbytes(t) > image.size() - at_byte) continue;
            at[to + std::string(t->name).substr(from.size())] = {image.data() + at_byte, pairs(t)};
        }
    }
    return at;
}

std::map<std::string, Model::TilesAt> DeviceWeights::experts() const {
    std::map<std::string, Model::TilesAt> at;
    for (const std::string& name : experts_here) {
        const ggml_tensor* t = by_name.at(name);
        at[name] = {t->data, pairs(t)};
    }
    return at;
}

} // namespace tridrake
