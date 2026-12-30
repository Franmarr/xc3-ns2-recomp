// SPDX-License-Identifier: GPL-3.0-or-later
// Live Model, Static Map (ScnObjMap), BVH, and DrMdo Streaming LOD & Draw Distance Enhancement for XC3 (Switch 2 Edition 3.0.0).
//
// Architecture:
//   - Wraps two virtual methods via nxrt::fn_register() (zero re-lifting of xc3_main.dll required):
//       1) DrMdoCtlSeamAll::update (main+0x104d280, vtable main+0x1aae068):
//            - DrMdo chunk streaming radius table (ctl+0xc98 -> entries[i]+0x30)
//            - Linked list of loaded ScnObjMap chunks (ctl+0xe00 -> map+0x8):
//                * Per-part BVH culling distance^2 nodes (part+0x18 -> node+0x10)
//                * Mesh LOD transition/cull distance table (map+0x38 -> entry+0x4, stride 0xc)
//       2) ScnObjModel::update (main+0x1041580, vtable main+0x1aadac8):
//            - Model BVH culling distance^2 nodes (model+0xcb8 -> node+0x10)
//            - Model LOD transition/cull distance table (model+0xca8 -> entry+0x4, stride 0xc)
//   - Original IEEE-754 float bits are recorded per resource table before first write.
//     Switching live between Original (1.0x) and higher presets in the F1 menu rewrites from exact saved originals
//     with zero drift and full bit-for-bit restoration on 1.0x.
//   - Steady-state cost at Original (1.0x): one relaxed atomic check + immediate tail-call (0% overhead).
//   - Steady-state cost when active (>1.0x): shared_lock cache hit + 2-slot spot-check per resource (~15 ns/table).
//     Spot-checks also detect freed & reallocated guest memory at the same address and re-capture fresh originals.

#include "xc3_lod.h"

#include <algorithm>
#include <atomic>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <memory>
#include <mutex>
#include <shared_mutex>
#include <unordered_map>
#include <vector>

#include "nxrt/config.h"
#include "nxrt/dispatch.h"
#include "nxrt/log.h"
#include "nxrt/memory.h"
#include "play_types.h"

namespace xc3::lod {
namespace {

constexpr uint64_t kRvaMapUpdate   = 0x104d280ull;  // DrMdoCtlSeamAll::update (vt=0x1aae068)
constexpr uint64_t kRvaModelUpdate = 0x1041580ull;  // ScnObjModel::update     (vt=0x1aadac8)
constexpr uint64_t kRvaScnRender   = 0x1b408c0ull;  // *(main+0x1b408c0) = ml::ScnRender* (from 0xfe93b0)

constexpr uint32_t kFpMapUpdate[4]   = {0xd503237fu, 0xd10283ffu, 0xa9077bfdu, 0xa90857f6u};
constexpr uint32_t kFpModelUpdate[4] = {0xd503237fu, 0xa9be7bfdu, 0xf9000bf3u, 0x910003fdu};

constexpr float kMultEpsilon     = 1.001f;
constexpr float kSmartCapMeters  = 360.0f;
constexpr float kSmartCapSq      = kSmartCapMeters * kSmartCapMeters;
constexpr float kStreamMaxMult   = 2.0f;
constexpr float kStreamCapMeters = 450.0f;
constexpr float kSentinelLin     = 1e6f;
constexpr float kSentinelSq      = 1e12f;

constexpr uint32_t kMaxListNodes   = 4096;
constexpr uint32_t kMaxParts       = 4096;
constexpr uint32_t kMaxMeshes      = 65536;
constexpr uint32_t kMaxBvhNodes    = 65536;
constexpr uint32_t kMaxLodGroupCnt = 16;
constexpr uint32_t kMaxStreamCnt   = 16384;

enum class TableKind : uint8_t {
    LodLinear = 0,
    BvhDistSq = 1,
    StreamDist = 2,
};

struct FloatSlot {
    uint32_t byte_off = 0;
    uint32_t orig_bits = 0;
    uint32_t cur_bits = 0;
};

struct PatchedTable {
    uint64_t base = 0;
    TableKind kind = TableKind::LodLinear;
    uint64_t gen = 0;
    std::atomic<uint64_t> last_seen{0};
    std::vector<FloatSlot> slots;
};

struct TableKey {
    uint64_t base;
    TableKind kind;
    bool operator==(const TableKey& o) const noexcept { return base == o.base && kind == o.kind; }
};

struct TableKeyHash {
    size_t operator()(const TableKey& k) const noexcept {
        uint64_t h = k.base ^ (static_cast<uint64_t>(k.kind) * 0x9e3779b97f4a7c15ull);
        h ^= h >> 33;
        h *= 0xff51afd7ed558ccdull;
        h ^= h >> 33;
        return static_cast<size_t>(h);
    }
};

nxrt::GuestFn g_orig_map_update = nullptr;
nxrt::GuestFn g_orig_model_update = nullptr;
uint64_t g_main_base = 0;

std::atomic<float> g_lod_mult{1.0f};
std::atomic<bool> g_smart_cap{true};
std::atomic<uint64_t> g_gen{1};
std::atomic<bool> g_any_patched{false};
std::atomic<uint64_t> g_frame_seq{0};
std::atomic<uint64_t> g_logged_gen{0};
std::atomic<bool> g_diag_scn_logged{false};

std::shared_mutex g_tables_mu;
std::unordered_map<TableKey, std::unique_ptr<PatchedTable>, TableKeyHash> g_tables;

inline bool is_valid_guest_addr(uint64_t addr, size_t len) noexcept {
    return addr >= 0x10000ull && nxrt::mem::is_mapped(addr, len);
}

template <typename T>
inline bool read_guest(uint64_t addr, T* out) noexcept {
    if (!is_valid_guest_addr(addr, sizeof(T))) return false;
    std::memcpy(out, reinterpret_cast<const void*>(addr), sizeof(T));
    return true;
}

inline void write_u32_guest(uint64_t addr, uint32_t bits) noexcept {
    if (!is_valid_guest_addr(addr, 4)) return;
    if ((addr & 3ull) == 0) {
        std::atomic_ref<uint32_t>(*reinterpret_cast<uint32_t*>(addr)).store(bits, std::memory_order_relaxed);
    } else {
        std::memcpy(reinterpret_cast<void*>(addr), &bits, 4);
    }
}

inline float bits_to_float(uint32_t b) noexcept {
    float f = 0.0f;
    std::memcpy(&f, &b, 4);
    return f;
}

inline uint32_t float_to_bits(float f) noexcept {
    uint32_t b = 0;
    std::memcpy(&b, &f, 4);
    return b;
}

inline float clamp_mult(float v) noexcept {
    if (!std::isfinite(v) || v < 1.0f) return 1.0f;
    if (v > 5.0f) return 5.0f;
    return v;
}

inline uint32_t compute_scaled_bits(uint32_t orig_bits, TableKind kind, float mult, bool smart_cap) noexcept {
    if (mult <= kMultEpsilon) return orig_bits;
    const float orig = bits_to_float(orig_bits);
    if (!std::isfinite(orig) || orig <= 0.0f) return orig_bits;

    float nv = orig;
    switch (kind) {
        case TableKind::LodLinear: {
            if (orig >= kSentinelLin) return orig_bits;
            nv = orig * mult;
            if (smart_cap) {
                const float cap = (orig > kSmartCapMeters) ? orig : kSmartCapMeters;
                if (nv > cap) nv = cap;
            }
            break;
        }
        case TableKind::BvhDistSq: {
            if (orig >= kSentinelSq) return orig_bits;
            nv = orig * (mult * mult);
            if (smart_cap) {
                const float cap = (orig > kSmartCapSq) ? orig : kSmartCapSq;
                if (nv > cap) nv = cap;
            }
            break;
        }
        case TableKind::StreamDist: {
            if (orig >= kSentinelLin) return orig_bits;
            const float sm = (mult > kStreamMaxMult) ? kStreamMaxMult : mult;
            nv = orig * sm;
            if (smart_cap) {
                const float cap = (orig > kStreamCapMeters) ? orig : kStreamCapMeters;
                if (nv > cap) nv = cap;
            }
            break;
        }
    }
    return float_to_bits(nv);
}

inline bool slot_matches_guest(uint64_t base, const FloatSlot& s) noexcept {
    uint32_t cur = 0;
    return read_guest(base + s.byte_off, &cur) && cur == s.cur_bits;
}

// Fast-path check under shared_lock: returns true if the table is already cached, still matches guest memory,
// and is already at `gen`. Avoids exclusive lock and BVH/mesh discovery on 99.99% of frames.
bool try_fast_hit(uint64_t base, TableKind kind, uint64_t gen, uint64_t frame_seq) {
    std::shared_lock lk(g_tables_mu);
    const auto it = g_tables.find(TableKey{base, kind});
    if (it == g_tables.end()) return false;
    PatchedTable& t = *it->second;
    if (t.gen != gen) return false;
    if (!t.slots.empty()) {
        if (!slot_matches_guest(base, t.slots.front())) return false;
        if (t.slots.size() > 1 && !slot_matches_guest(base, t.slots.back())) return false;
    }
    t.last_seen.store(frame_seq, std::memory_order_relaxed);
    return true;
}

// Apply or refresh a discovered set of float byte offsets relative to `base`.
// If an existing entry for (base, kind) has matching `cur_bits` on its existing slots, reuses its exact saved `orig_bits`;
// if the buffer was freed and reallocated by the guest (mismatch), discards stale originals and captures fresh ones.
void apply_table_offsets(uint64_t base, TableKind kind, std::vector<uint32_t>& offsets,
                         float mult, bool smart_cap, uint64_t gen, uint64_t frame_seq) {
    if (offsets.empty()) return;
    std::sort(offsets.begin(), offsets.end());
    offsets.erase(std::unique(offsets.begin(), offsets.end()), offsets.end());

    std::unique_lock lk(g_tables_mu);
    auto& ptr = g_tables[TableKey{base, kind}];
    if (!ptr) {
        ptr = std::make_unique<PatchedTable>();
        ptr->base = base;
        ptr->kind = kind;
    }
    PatchedTable& t = *ptr;

    // Detect if existing cached slots still correspond to this live buffer (not freed & reused by guest).
    bool cache_valid = !t.slots.empty();
    if (cache_valid) {
        if (!slot_matches_guest(base, t.slots.front()) ||
            (t.slots.size() > 1 && !slot_matches_guest(base, t.slots.back()))) {
            cache_valid = false;
        }
    }

    if (cache_valid && t.slots.size() == offsets.size()) {
        // Fast re-apply from saved exact original bits (same layout, new preset generation).
        bool all_same_layout = true;
        for (size_t i = 0; i < offsets.size(); ++i) {
            if (t.slots[i].byte_off != offsets[i]) {
                all_same_layout = false;
                break;
            }
        }
        if (all_same_layout) {
            for (FloatSlot& s : t.slots) {
                // Double-check this individual slot wasn't overwritten by the game; if so, treat new value as original.
                uint32_t cur = 0;
                if (!read_guest(base + s.byte_off, &cur)) continue;
                if (cur != s.cur_bits) s.orig_bits = cur;
                const uint32_t target = compute_scaled_bits(s.orig_bits, kind, mult, smart_cap);
                if (target != cur) write_u32_guest(base + s.byte_off, target);
                s.cur_bits = target;
            }
            t.gen = gen;
            t.last_seen.store(frame_seq, std::memory_order_relaxed);
            if (mult > kMultEpsilon) g_any_patched.store(true, std::memory_order_release);
            return;
        }
    }

    // Build map of valid prior slots (in case a new part added offsets to a shared lod_entries table).
    std::unordered_map<uint32_t, FloatSlot> prev_slots;
    if (cache_valid) {
        prev_slots.reserve(t.slots.size());
        for (const FloatSlot& s : t.slots) prev_slots.emplace(s.byte_off, s);
    }

    std::vector<FloatSlot> next_slots;
    next_slots.reserve(offsets.size());
    for (uint32_t off : offsets) {
        uint32_t cur = 0;
        if (!read_guest(base + off, &cur)) continue;
        uint32_t orig = cur;
        if (auto pit = prev_slots.find(off); pit != prev_slots.end() && pit->second.cur_bits == cur) {
            orig = pit->second.orig_bits;
        } else {
            // Only track finite positive non-sentinel floats so untouched sentinels/zeros stay untouched.
            const float f = bits_to_float(cur);
            const float sentinel = (kind == TableKind::BvhDistSq) ? kSentinelSq : kSentinelLin;
            if (!std::isfinite(f) || f <= 0.0f || f >= sentinel) continue;
        }
        const uint32_t target = compute_scaled_bits(orig, kind, mult, smart_cap);
        if (target != cur) write_u32_guest(base + off, target);
        next_slots.push_back(FloatSlot{off, orig, target});
    }

    t.slots = std::move(next_slots);
    t.gen = gen;
    t.last_seen.store(frame_seq, std::memory_order_relaxed);
    if (mult > kMultEpsilon && !t.slots.empty()) {
        g_any_patched.store(true, std::memory_order_release);
    }
}

// Re-apply an already-cached table on preset change without re-walking BVH/meshes when layout is already known.
bool try_reapply_cached(uint64_t base, TableKind kind, float mult, bool smart_cap, uint64_t gen, uint64_t frame_seq) {
    {
        std::shared_lock lk(g_tables_mu);
        const auto it = g_tables.find(TableKey{base, kind});
        if (it == g_tables.end() || it->second->slots.empty()) return false;
    }
    std::unique_lock lk(g_tables_mu);
    const auto it = g_tables.find(TableKey{base, kind});
    if (it == g_tables.end()) return false;
    PatchedTable& t = *it->second;
    if (t.slots.empty()) return false;
    if (!slot_matches_guest(base, t.slots.front()) ||
        (t.slots.size() > 1 && !slot_matches_guest(base, t.slots.back()))) {
        return false;  // guest reallocated buffer -> caller must re-discover
    }
    if (t.gen != gen) {
        for (FloatSlot& s : t.slots) {
            uint32_t cur = 0;
            if (!read_guest(base + s.byte_off, &cur)) continue;
            if (cur != s.cur_bits) s.orig_bits = cur;
            const uint32_t target = compute_scaled_bits(s.orig_bits, kind, mult, smart_cap);
            if (target != cur) write_u32_guest(base + s.byte_off, target);
            s.cur_bits = target;
        }
        t.gen = gen;
    }
    t.last_seen.store(frame_seq, std::memory_order_relaxed);
    if (mult > kMultEpsilon) g_any_patched.store(true, std::memory_order_release);
    return true;
}

// Walk a Monolith Soft 32-byte BVH tree (shared layout by ScnObjMap parts and ScnObjModel).
// Collects BVH node max_dist_sq byte offsets (+0x10) and optionally leaf mesh indices (for ScnObjMap LOD discovery).
void walk_bvh_tree(uint64_t idx_base, uint64_t bvh_nodes, int32_t root_count,
                   std::vector<uint32_t>& out_bvh_offs, std::vector<uint32_t>* out_leaf_meshes) {
    if (root_count <= 0 || static_cast<uint32_t>(root_count) > kMaxBvhNodes) return;
    if (!is_valid_guest_addr(idx_base, 0x20) || !is_valid_guest_addr(bvh_nodes, static_cast<size_t>(root_count) * 0x20)) return;

    std::vector<uint8_t> visited(std::min<uint32_t>(kMaxBvhNodes, 4096), 0);
    std::vector<uint32_t> stack;
    stack.reserve(static_cast<size_t>(root_count) * 4);
    for (int32_t r = 0; r < root_count; ++r) {
        stack.push_back(static_cast<uint32_t>(r));
    }

    while (!stack.empty()) {
        const uint32_t idx = stack.back();
        stack.pop_back();
        if (idx >= kMaxBvhNodes) continue;
        if (idx >= visited.size()) visited.resize(std::min<size_t>(kMaxBvhNodes, static_cast<size_t>(idx) * 2 + 64), 0);
        if (visited[idx]) continue;
        visited[idx] = 1;

        const uint32_t node_off = idx * 0x20u;
        const uint64_t node_addr = bvh_nodes + node_off;
        if (!is_valid_guest_addr(node_addr, 0x20)) continue;

        out_bvh_offs.push_back(node_off + 0x10u);

        uint32_t child_off = 0, leaf_off = 0;
        uint16_t child_cnt = 0, leaf_cnt = 0;
        std::memcpy(&child_off, reinterpret_cast<const void*>(node_addr + 0x14), 4);
        std::memcpy(&leaf_off,  reinterpret_cast<const void*>(node_addr + 0x18), 4);
        std::memcpy(&child_cnt, reinterpret_cast<const void*>(node_addr + 0x1c), 2);
        std::memcpy(&leaf_cnt,  reinterpret_cast<const void*>(node_addr + 0x1e), 2);

        if (child_cnt > 0 && child_cnt <= 256 && child_off < 0x10000000u) {
            const uint64_t children_addr = idx_base + child_off;
            if (is_valid_guest_addr(children_addr, static_cast<size_t>(child_cnt) * 2)) {
                for (uint16_t c = 0; c < child_cnt; ++c) {
                    uint16_t cidx = 0;
                    std::memcpy(&cidx, reinterpret_cast<const void*>(children_addr + static_cast<uint64_t>(c) * 2), 2);
                    if (cidx < kMaxBvhNodes) stack.push_back(cidx);
                }
            }
        }

        if (out_leaf_meshes && leaf_cnt > 0 && leaf_cnt <= 4096 && leaf_off < 0x10000000u) {
            const uint64_t leaves_addr = idx_base + leaf_off;
            if (is_valid_guest_addr(leaves_addr, static_cast<size_t>(leaf_cnt) * 4)) {
                for (uint16_t l = 0; l < leaf_cnt; ++l) {
                    uint32_t midx = 0;
                    std::memcpy(&midx, reinterpret_cast<const void*>(leaves_addr + static_cast<uint64_t>(l) * 4), 4);
                    if (midx < kMaxMeshes) out_leaf_meshes->push_back(midx);
                }
            }
        }
    }
}

void collect_lod_entries_for_mesh(uint64_t mesh_desc_addr, uint64_t lod_groups, uint64_t lod_entries,
                                  std::vector<uint32_t>& out_lod_offs) {
    uint32_t grp_idx = 0;
    if (!read_guest(mesh_desc_addr + 0x5c, &grp_idx) || grp_idx >= kMaxMeshes) return;
    const uint64_t grp_addr = lod_groups + static_cast<uint64_t>(grp_idx) * 8ull;
    uint32_t words[2] = {};
    if (!is_valid_guest_addr(grp_addr, 8)) return;
    std::memcpy(words, reinterpret_cast<const void*>(grp_addr), 8);
    const uint32_t start = words[0] & 0x0fffffffu;
    const uint32_t cnt = words[1];
    if (cnt == 0 || cnt > kMaxLodGroupCnt || start > 0x00100000u) return;
    if (!is_valid_guest_addr(lod_entries + static_cast<uint64_t>(start) * 12ull, static_cast<size_t>(cnt) * 12ull)) return;
    for (uint32_t i = 0; i < cnt; ++i) {
        out_lod_offs.push_back((start + i) * 12u + 4u);
    }
}

void prune_stale_tables(uint64_t frame_seq, float mult) {
    std::unique_lock lk(g_tables_mu);
    if (mult <= kMultEpsilon) {
        // Restore every still-mapped, still-matching table (including currently off-screen models) immediately
        // back to exact original float bits, then clear the cache and return to zero-overhead idle mode.
        size_t restored_tables = 0;
        for (const auto& [k, tp] : g_tables) {
            PatchedTable& t = *tp;
            if (t.slots.empty()) continue;
            if (!slot_matches_guest(t.base, t.slots.front()) ||
                (t.slots.size() > 1 && !slot_matches_guest(t.base, t.slots.back()))) {
                continue;  // buffer was freed/reused by the guest; do not touch
            }
            for (FloatSlot& s : t.slots) {
                uint32_t cur = 0;
                if (read_guest(t.base + s.byte_off, &cur) && cur == s.cur_bits && cur != s.orig_bits) {
                    write_u32_guest(t.base + s.byte_off, s.orig_bits);
                }
                s.cur_bits = s.orig_bits;
            }
            ++restored_tables;
        }
        g_tables.clear();
        g_any_patched.store(false, std::memory_order_release);
        if (restored_tables > 0) {
            NXLOG_I("xc3.lod", "restored Original (1.00x) across %zu cached tables (now zero-overhead)", restored_tables);
        }
        return;
    }

    for (auto it = g_tables.begin(); it != g_tables.end();) {
        const PatchedTable& t = *it->second;
        const uint64_t seen = t.last_seen.load(std::memory_order_relaxed);
        const bool too_old = (frame_seq > seen + 600);
        const bool unmapped = !is_valid_guest_addr(t.base, 4);
        if (too_old || unmapped) {
            it = g_tables.erase(it);
        } else {
            ++it;
        }
    }
}

void maybe_log_status(float mult, bool smart_cap, uint64_t gen) {
    if (g_logged_gen.load(std::memory_order_relaxed) == gen) return;
    if (g_logged_gen.exchange(gen, std::memory_order_relaxed) == gen) return;

    size_t n_tables = 0, n_lod = 0, n_bvh = 0, n_stream = 0;
    {
        std::shared_lock lk(g_tables_mu);
        n_tables = g_tables.size();
        for (const auto& [k, tp] : g_tables) {
            if (k.kind == TableKind::LodLinear) n_lod += tp->slots.size();
            else if (k.kind == TableKind::BvhDistSq) n_bvh += tp->slots.size();
            else if (k.kind == TableKind::StreamDist) n_stream += tp->slots.size();
        }
    }
    if (mult <= kMultEpsilon) {
        NXLOG_I("xc3.lod", "restored Original (1.00x) across %zu active tables (lod=%zu, bvh=%zu, stream=%zu)",
                n_tables, n_lod, n_bvh, n_stream);
    } else {
        NXLOG_I("xc3.lod", "active mult=%.2fx smart_cap=%s (tables=%zu: lod=%zu, bvh=%zu, stream=%zu)",
                mult, smart_cap ? "on(360m)" : "off", n_tables, n_lod, n_bvh, n_stream);
    }

    // One-time read-only diagnostic of XC3's built-in global LOD degradation scale (ScnRender+0x1cd34).
    if (!g_diag_scn_logged.exchange(true, std::memory_order_relaxed) && g_main_base) {
        uint64_t scn_render = 0;
        if (read_guest(g_main_base + kRvaScnRender, &scn_render) && scn_render) {
            float s0 = 0.0f, s1 = 0.0f;
            if (read_guest(scn_render + 0x1cd34ull, &s0) && read_guest(scn_render + 0x1cd38ull, &s1)) {
                NXLOG_I("xc3.lod", "diag: ScnRender+0x1cd34 global LOD bias slots = [%.3f, %.3f]", s0, s1);
            }
        }
    }
}

// ---- DrMdoCtlSeamAll::update (main+0x104d280) -----------------------------------------------------------------------
void process_map_controller(uint64_t ctl, float mult, bool smart_cap, uint64_t gen, uint64_t frame_seq) {
    if (!is_valid_guest_addr(ctl, 0xe08)) return;

    // 1. DrMdo streaming distance table (ctl+0xc98 -> hdr+0x20 count, hdr+0x24 offset, stride 0x40, float at +0x30).
    uint64_t stream_hdr = 0;
    if (read_guest(ctl + 0xc98ull, &stream_hdr) && is_valid_guest_addr(stream_hdr, 0x28)) {
        int32_t cnt = 0;
        uint32_t off = 0;
        if (read_guest(stream_hdr + 0x20ull, &cnt) && read_guest(stream_hdr + 0x24ull, &off) &&
            cnt > 0 && static_cast<uint32_t>(cnt) <= kMaxStreamCnt && off < 0x10000000u) {
            const uint64_t entries = stream_hdr + off;
            if (!try_fast_hit(entries, TableKind::StreamDist, gen, frame_seq) &&
                !try_reapply_cached(entries, TableKind::StreamDist, mult, smart_cap, gen, frame_seq)) {
                std::vector<uint32_t> offs;
                offs.reserve(static_cast<size_t>(cnt));
                for (int32_t i = 0; i < cnt; ++i) {
                    offs.push_back(static_cast<uint32_t>(i) * 0x40u + 0x30u);
                }
                apply_table_offsets(entries, TableKind::StreamDist, offs, mult, smart_cap, gen, frame_seq);
            }
        }
    }

    // 2. Linked list of loaded ScnObjMap chunks (ctl+0xe00 -> next at +0x8).
    uint64_t map = 0;
    if (!read_guest(ctl + 0xe00ull, &map)) return;

    for (uint32_t guard = 0; map && guard < kMaxListNodes; ++guard) {
        if (!is_valid_guest_addr(map, 0x138)) break;

        uint64_t next_map = 0;
        read_guest(map + 0x8ull, &next_map);

        uint64_t active_res = 0;
        if (!read_guest(map + 0x48ull, &active_res) || !active_res) {
            map = next_map;
            continue;
        }

        uint64_t hdr0 = 0, lod_groups = 0, lod_entries = 0, parts_arr = 0;
        int32_t part_count = 0;
        if (!read_guest(map + 0x28ull, &hdr0) ||
            !read_guest(map + 0x30ull, &lod_groups) ||
            !read_guest(map + 0x38ull, &lod_entries) ||
            !read_guest(map + 0x110ull, &parts_arr) ||
            !read_guest(map + 0x130ull, &part_count) ||
            part_count <= 0 || static_cast<uint32_t>(part_count) > kMaxParts) {
            map = next_map;
            continue;
        }

        const bool lod_already_ok = lod_entries &&
            (try_fast_hit(lod_entries, TableKind::LodLinear, gen, frame_seq) ||
             try_reapply_cached(lod_entries, TableKind::LodLinear, mult, smart_cap, gen, frame_seq));

        std::vector<uint32_t> map_lod_offs;
        if (!lod_already_ok && lod_groups && lod_entries && hdr0 && is_valid_guest_addr(hdr0, 0x30)) {
            // Cover all part-0 meshes directly from hdr0 (including non-BVH dynamic/instanced map meshes).
            uint32_t mcnt = 0, moff = 0;
            if (read_guest(hdr0 + 0x14ull, &mcnt) && read_guest(hdr0 + 0x18ull, &moff) &&
                mcnt > 0 && mcnt <= kMaxMeshes && moff < 0x10000000u) {
                const uint64_t mdescs = hdr0 + moff;
                if (is_valid_guest_addr(mdescs, static_cast<size_t>(mcnt) * 0x70ull)) {
                    for (uint32_t m = 0; m < mcnt; ++m) {
                        collect_lod_entries_for_mesh(mdescs + static_cast<uint64_t>(m) * 0x70ull,
                                                     lod_groups, lod_entries, map_lod_offs);
                    }
                }
            }
        }

        if (is_valid_guest_addr(parts_arr, static_cast<size_t>(part_count) * 8ull)) {
            for (int32_t p = 0; p < part_count; ++p) {
                uint64_t part = 0;
                if (!read_guest(parts_arr + static_cast<uint64_t>(p) * 8ull, &part) || !is_valid_guest_addr(part, 0x20)) continue;

                uint64_t part_hdr = 0, mesh_descs = 0, bvh_nodes = 0;
                if (!read_guest(part + 0x0ull, &part_hdr) || !read_guest(part + 0x18ull, &bvh_nodes) ||
                    !part_hdr || !bvh_nodes) continue;
                read_guest(part + 0x8ull, &mesh_descs);

                const bool bvh_ok = try_fast_hit(bvh_nodes, TableKind::BvhDistSq, gen, frame_seq) ||
                                    try_reapply_cached(bvh_nodes, TableKind::BvhDistSq, mult, smart_cap, gen, frame_seq);

                if (!bvh_ok || (!lod_already_ok && p > 0)) {
                    int32_t root_count = 0;
                    const uint64_t rc_addr = (p == 0 && hdr0) ? (hdr0 + 0x2cull) : (part_hdr + 0x18ull);
                    if (!read_guest(rc_addr, &root_count) || root_count <= 0) continue;

                    std::vector<uint32_t> bvh_offs;
                    std::vector<uint32_t> leaf_meshes;
                    walk_bvh_tree(part_hdr, bvh_nodes, root_count, bvh_offs,
                                  (!lod_already_ok && mesh_descs && lod_groups && lod_entries) ? &leaf_meshes : nullptr);

                    if (!bvh_ok && !bvh_offs.empty()) {
                        apply_table_offsets(bvh_nodes, TableKind::BvhDistSq, bvh_offs, mult, smart_cap, gen, frame_seq);
                    }
                    if (!lod_already_ok && !leaf_meshes.empty() && mesh_descs && lod_groups && lod_entries) {
                        std::sort(leaf_meshes.begin(), leaf_meshes.end());
                        leaf_meshes.erase(std::unique(leaf_meshes.begin(), leaf_meshes.end()), leaf_meshes.end());
                        for (uint32_t midx : leaf_meshes) {
                            collect_lod_entries_for_mesh(mesh_descs + static_cast<uint64_t>(midx) * 0x70ull,
                                                         lod_groups, lod_entries, map_lod_offs);
                        }
                    }
                }
            }
        }

        if (!lod_already_ok && lod_entries && !map_lod_offs.empty()) {
            apply_table_offsets(lod_entries, TableKind::LodLinear, map_lod_offs, mult, smart_cap, gen, frame_seq);
        }

        map = next_map;
    }
}

void wrap_map_update(::Ctx* c) {
    const uint64_t frame_seq = g_frame_seq.fetch_add(1, std::memory_order_relaxed) + 1;
    // Periodic fallback sync (~once per second) in case nxrt.ini was edited outside the F1 menu.
    if ((frame_seq & 63ull) == 1ull) sync_config();

    const float mult = g_lod_mult.load(std::memory_order_relaxed);
    if (mult > kMultEpsilon || g_any_patched.load(std::memory_order_acquire)) {
        const bool smart_cap = g_smart_cap.load(std::memory_order_relaxed);
        const uint64_t gen = g_gen.load(std::memory_order_acquire);
        if (mult <= kMultEpsilon) {
            prune_stale_tables(frame_seq, mult);
            g_logged_gen.store(gen, std::memory_order_relaxed);
        } else {
            if (c && c->x[0]) {
                process_map_controller(c->x[0], mult, smart_cap, gen, frame_seq);
            }
            if ((frame_seq % 300ull) == 0ull) {
                prune_stale_tables(frame_seq, mult);
            }
            maybe_log_status(mult, smart_cap, gen);
        }
    }

    if (g_orig_map_update) g_orig_map_update(c);
}

// ---- ScnObjModel::update (main+0x1041580) ---------------------------------------------------------------------------
void process_model(uint64_t model, float mult, bool smart_cap, uint64_t gen, uint64_t frame_seq) {
    if (!is_valid_guest_addr(model, 0xcd0)) return;

    uint64_t hdr = 0, lod_groups = 0, lod_entries = 0, bvh_nodes = 0, mesh_descs = 0;
    uint32_t mesh_count = 0;
    if (!read_guest(model + 0xc98ull, &hdr) || !hdr) return;
    read_guest(model + 0xca0ull, &lod_groups);
    read_guest(model + 0xca8ull, &lod_entries);
    read_guest(model + 0xcb8ull, &bvh_nodes);
    read_guest(model + 0xcc0ull, &mesh_descs);
    read_guest(model + 0xcc8ull, &mesh_count);

    // 1. Model LOD entries table (model+0xca8, stride 0xc, float at +4).
    if (lod_entries && lod_groups && mesh_descs && mesh_count > 0 && mesh_count <= kMaxMeshes) {
        if (!try_fast_hit(lod_entries, TableKind::LodLinear, gen, frame_seq) &&
            !try_reapply_cached(lod_entries, TableKind::LodLinear, mult, smart_cap, gen, frame_seq)) {
            std::vector<uint32_t> lod_offs;
            lod_offs.reserve(static_cast<size_t>(mesh_count) * 2);
            for (uint32_t m = 0; m < mesh_count; ++m) {
                collect_lod_entries_for_mesh(mesh_descs + static_cast<uint64_t>(m) * 0x70ull,
                                             lod_groups, lod_entries, lod_offs);
            }
            if (!lod_offs.empty()) {
                apply_table_offsets(lod_entries, TableKind::LodLinear, lod_offs, mult, smart_cap, gen, frame_seq);
            }
        }
    }

    // 2. Model BVH nodes (model+0xcb8, stride 0x20, max_dist_sq at +0x10).
    if (bvh_nodes) {
        if (!try_fast_hit(bvh_nodes, TableKind::BvhDistSq, gen, frame_seq) &&
            !try_reapply_cached(bvh_nodes, TableKind::BvhDistSq, mult, smart_cap, gen, frame_seq)) {
            int32_t root_count = 0;
            if (read_guest(hdr + 0x2cull, &root_count) && root_count > 0) {
                std::vector<uint32_t> bvh_offs;
                walk_bvh_tree(hdr, bvh_nodes, root_count, bvh_offs, nullptr);
                if (!bvh_offs.empty()) {
                    apply_table_offsets(bvh_nodes, TableKind::BvhDistSq, bvh_offs, mult, smart_cap, gen, frame_seq);
                }
            }
        }
    }
}

void wrap_model_update(::Ctx* c) {
    const float mult = g_lod_mult.load(std::memory_order_relaxed);
    if (mult > kMultEpsilon || g_any_patched.load(std::memory_order_acquire)) {
        const bool smart_cap = g_smart_cap.load(std::memory_order_relaxed);
        const uint64_t gen = g_gen.load(std::memory_order_acquire);
        const uint64_t frame_seq = g_frame_seq.load(std::memory_order_relaxed);
        if (c && c->x[0]) {
            process_model(c->x[0], mult, smart_cap, gen, frame_seq);
        }
    }
    if (g_orig_model_update) g_orig_model_update(c);
}

bool verify_fingerprint(uint64_t va, const uint32_t expected[4]) {
    if (!is_valid_guest_addr(va, 16)) return false;
    uint32_t op[4] = {};
    std::memcpy(op, reinterpret_cast<const void*>(va), sizeof op);
    return op[0] == expected[0] && op[1] == expected[1] && op[2] == expected[2] && op[3] == expected[3];
}

// ---- F1 Graphics menu choices ---------------------------------------------------------------------------------------
constexpr nxrt::play::GameChoiceOption kLodMultOpts[] = {
    {"1.0", "原版 (1.0x 默认)", "Original (1.0x default)"},
    {"1.5", "中 (1.5x)",       "Medium (1.5x)"},
    {"2.0", "高 (2.0x 推荐)",   "High (2.0x recommended)"},
    {"3.0", "极高 (3.0x)",     "Very High (3.0x)"},
    {"4.0", "极致 (4.0x)",     "Ultra (4.0x)"},
};

constexpr nxrt::play::GameChoiceOption kLodSmartCapOpts[] = {
    {"true",  "开启 (推荐，360m 上限)", "On (recommended, 360 m cap)"},
    {"false", "关闭 (无上限)",         "Off (uncapped)"},
};

constexpr nxrt::play::GameChoice kLodChoices[] = {
    {
        "xc3_lod_mult", "xc3", "lod_dist_mult", nullptr,
        "LOD 与视距倍率", "LOD & Draw Distance",
        "实时放大地形、建筑、道具与模型细节切换（LOD）和区块流式加载距离。原版 (1.0x) 为主机默认且零额外开销；推荐 1.5x ~ 2.0x。写入 [xc3] lod_dist_mult，实时生效。",
        "Scales terrain, building, prop, and model LOD / culling and chunk streaming distances live. Original (1.0x) keeps stock console behavior with zero overhead; 1.5x-2.0x recommended. Writes [xc3] lod_dist_mult; applies live.",
        kLodMultOpts, static_cast<unsigned>(sizeof(kLodMultOpts) / sizeof(kLodMultOpts[0])),
        &sync_config,
    },
    {
        "xc3_lod_cap", "xc3", "lod_smart_cap", nullptr,
        "360 米远景智能上限", "Smart horizon cap (360 m)",
        "限制放大后的 LOD 阈值不超过 360 米（原本更远的地标保持原版距离），避免开阔场景下 CPU/GPU 负载和温度飙升。写入 [xc3] lod_smart_cap，实时生效。",
        "Caps boosted LOD thresholds at 360 m (already farther landmarks stay stock) to prevent CPU/GPU temperature spikes in large vistas. Writes [xc3] lod_smart_cap; applies live.",
        kLodSmartCapOpts, static_cast<unsigned>(sizeof(kLodSmartCapOpts) / sizeof(kLodSmartCapOpts[0])),
        &sync_config,
    },
};

}  // namespace

void sync_config() {
    const float mult = clamp_mult(static_cast<float>(nxrt::config_get_double("xc3", "lod_dist_mult", 1.0)));
    const bool smart_cap = nxrt::config_get_bool("xc3", "lod_smart_cap", true);

    const float prev_mult = g_lod_mult.load(std::memory_order_relaxed);
    const bool prev_cap = g_smart_cap.load(std::memory_order_relaxed);
    if (std::fabs(mult - prev_mult) > 0.0005f || smart_cap != prev_cap) {
        g_lod_mult.store(mult, std::memory_order_relaxed);
        g_smart_cap.store(smart_cap, std::memory_order_relaxed);
        g_gen.fetch_add(1, std::memory_order_release);
    }
}

const nxrt::play::GameChoice* f1_choices(unsigned* count) {
    if (count) *count = static_cast<unsigned>(sizeof(kLodChoices) / sizeof(kLodChoices[0]));
    return kLodChoices;
}

void arm_xc3_lod(uint64_t main_base) {
    g_main_base = main_base;
    sync_config();

    const uint64_t map_va = main_base + kRvaMapUpdate;
    const uint64_t model_va = main_base + kRvaModelUpdate;

    const bool map_fp_ok = verify_fingerprint(map_va, kFpMapUpdate);
    const bool model_fp_ok = verify_fingerprint(model_va, kFpModelUpdate);
    if (!map_fp_ok || !model_fp_ok) {
        NXLOG_I("xc3.lod", "main binary fingerprint differs (map=%d model=%d); LOD hooks skipped",
                map_fp_ok ? 1 : 0, model_fp_ok ? 1 : 0);
        return;
    }

    g_orig_map_update = nxrt::fn_lookup(map_va);
    g_orig_model_update = nxrt::fn_lookup(model_va);
    if (g_orig_map_update) nxrt::fn_register(map_va, wrap_map_update);
    if (g_orig_model_update) nxrt::fn_register(model_va, wrap_model_update);

    NXLOG_I("xc3.lod", "armed live LOD & draw distance hooks (map=0x%llx:%d model=0x%llx:%d, mult=%.2fx, smart_cap=%d)",
            static_cast<unsigned long long>(kRvaMapUpdate), g_orig_map_update != nullptr ? 1 : 0,
            static_cast<unsigned long long>(kRvaModelUpdate), g_orig_model_update != nullptr ? 1 : 0,
            g_lod_mult.load(std::memory_order_relaxed),
            g_smart_cap.load(std::memory_order_relaxed) ? 1 : 0);
}

}  // namespace xc3::lod
