// SPDX-License-Identifier: GPL-3.0-or-later
// Conservative live Grass & Foliage Distance extension for XC3 NS2 (3.0.0) without re-lifting xc3_main.dll.
//
// Binary-verified layout (XC3 Switch 2 Edition 3.0.0 main):
//   main + 0x104d280 : DrMdoCtlSeamAll::update(DrMdoCtlSeamAll* this)  [virtual, vt = main + 0x1aae068, pacibsp]
//   main + 0x1b408c0 : ScnRender* g_scn_render                         [read by 0xfe93b0]
//   ScnRender + 0x88    : DrMdo*                                       [stored at 0xfe9ecc]
//   ScnRender + 0x1cd48 : float mpf_work_dist_bias (m, default 0.0f)   [setter 0xfc5c40; used in 0x1025f60/0x10262c0/0x10297f4/0x102a570/0x102af38]
//   DrMdo + 0x50        : DrMdoStagingVb* (cap=0x80000, max_slots=0x200, active_slots=+0x8, used_bytes=+0xc) [0xff1fac -> 0x10c2e70]
//   DrMdoCtlSeamAll + 0x28  : ScnRender*
//   DrMdoCtlSeamAll + 0xe38 : DrMdoCtlSeamMpf* list head               [next = node + 0x08]
//   DrMdoCtlSeamMpf + 0x20  : DrMdoCtlMpfAutoMgr*                      [pool_base=+0x138, size=0x2c0000, free_head=+0x128]
//   DrMdoCtlSeamMpf + 0x56  : int16_t type_cnt                         [work->types array length, 0x10ea540/0x10e9edc]
//   DrMdoCtlSeamMpf + 0x5c  : int32_t loaded_sub_tiles                 [stock max = 10, 0x10e9f40]
//   DrMdoCtlSeamMpf + 0xd8  : DrMdoCtlMpfAuto*                         [passed to 0x101ed40 at 0x10ea528 ldp x4,x0,[x20,#0xd0]]
//   DrMdoCtlSeamMpf + 0xe0  : DrMdoCtlMpfWork*                         [passed to 0x1025d80 at 0x10ea504]
//   DrMdoCtlMpfAuto + 0x00  : hdr* -> int32_t layer_cnt at hdr+0x00
//   DrMdoCtlMpfAuto + 0x08  : layers* (stride 0x0c: u8 density +0, u8 mode +1, u8 type_id +4, u8 sub_mode +5, float dist +8)
//   DrMdoCtlMpfAuto + 0xc0  : last_cam_xz* (stride 0x10: float x +0, float z +8)
//   DrMdoCtlMpfWork + 0x00  : types* (stride 0x18: float dist +0x0c)
#include "xc3_grass.h"

#include <algorithm>
#include <atomic>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <unordered_map>
#include <vector>

#include "nxrt/config.h"
#include "nxrt/dispatch.h"
#include "nxrt/log.h"
#include "play_types.h"

namespace xc3::grass {
namespace {

constexpr const char* kTag = "grass";

// Binary RVAs (XC3 3.0.0 main)
constexpr uint64_t kRvaSeamAllUpdate = 0x104d280ULL;
constexpr uint64_t kRvaScnRenderGlobal = 0x1b408c0ULL;
constexpr uint32_t kPacibspInsn = 0xd503237fu;

// Struct offsets
constexpr uint64_t kOffSeamAllScnRender = 0x28ULL;
constexpr uint64_t kOffSeamAllMpfList = 0xe38ULL;

constexpr uint64_t kOffMpfNext = 0x08ULL;
constexpr uint64_t kOffMpfAutoMgr = 0x20ULL;
constexpr uint64_t kOffMpfTypeCnt = 0x56ULL;
constexpr uint64_t kOffMpfSubTileCnt = 0x5cULL;
constexpr uint64_t kOffMpfLoaded = 0x78ULL;       // non-null once MPF chunk finished streaming (0x1057068)
constexpr uint64_t kOffMpfAuto = 0xd8ULL;
constexpr uint64_t kOffMpfWork = 0xe0ULL;

constexpr uint64_t kOffAutoHdr = 0x00ULL;
constexpr uint64_t kOffAutoLayers = 0x08ULL;
constexpr uint64_t kOffAutoLastCam = 0xc0ULL;
constexpr uint64_t kStrideAutoLayer = 0x0cULL;
constexpr uint64_t kOffAutoLayerDist = 0x08ULL;
constexpr uint64_t kStrideAutoLastCam = 0x10ULL;

constexpr uint64_t kOffWorkTypes = 0x00ULL;
constexpr uint64_t kStrideWorkType = 0x18ULL;
constexpr uint64_t kOffWorkTypeDist = 0x0cULL;

constexpr uint64_t kOffScnRenderDrMdo = 0x88ULL;
constexpr uint64_t kOffScnRenderMpfWorkBias = 0x1cd48ULL;

constexpr uint64_t kOffDrMdoStagingVb = 0x50ULL;
constexpr uint32_t kStockStagingVbCap = 0x80000u;     // 512 KiB
constexpr uint32_t kStockStagingVbSlots = 0x200u;     // 512 slots

constexpr uint64_t kOffAutoMgrFreeHead = 0x128ULL;
constexpr uint64_t kOffAutoMgrPoolBase = 0x138ULL;
constexpr uint32_t kStockAutoPoolBytes = 0x2c0000u;   // 2,816 KiB (2.75 MiB)
constexpr uint32_t kStockSubTileCap = 10u;

// Conservative safety limits for stock un-relifted Switch-1 buffers
constexpr float kMinMult = 1.0f;
constexpr float kMaxMult = 1.5f;
constexpr float kLt40Split = 40.0f;
constexpr float kLt40MaxScaled = 39.5f;   // Keep <40 m layers in 0x1022160 so auto+0x6c flags stay bit-reversible.
constexpr float kGe40MaxScaled = 95.0f;   // Ceiling for >=40 m procedural carpet layers.
constexpr float kWorkMaxScaled = 140.0f;  // Ceiling for hand-placed wildflowers/shrubs (MpfWork).

// Emergency auto-throttle thresholds (~85% of stock non-bounds-checked buffers)
constexpr uint32_t kGuardStagingBytes = 440u * 1024u;   // out of 512 KiB
constexpr uint32_t kGuardStagingSlots = 450u;           // out of 512 slots
constexpr uint32_t kGuardPoolMinFree = 192u * 1024u;    // out of 2,816 KiB

struct TrackedArray {
    uint32_t count = 0;
    uint64_t last_seen_frame = 0;
    std::vector<float> orig;
    std::vector<float> written;
};

// State (written from UI thread via atomics; per-frame hook runs exclusively on guest-83).
std::atomic<float> g_target_mult{1.0f};
std::atomic<uint32_t> g_config_epoch{0};

uint64_t g_main_base = 0;
nxrt::GuestFn g_orig_seam_all_update = nullptr;

// guest-83 thread-only state (zero locks in the hot path!)
bool g_any_modified = false;
bool g_guard_tripped = false;
float g_applied_mult = 1.0f;
uint32_t g_seen_epoch = 0;
uint64_t g_frame_seq = 0;

bool g_scn_bias_tracked = false;
float g_scn_bias_base = 0.0f;
float g_scn_bias_written = 0.0f;

std::unordered_map<uint64_t, TrackedArray> g_auto_arrays;
std::unordered_map<uint64_t, TrackedArray> g_work_arrays;

// Telemetry window state (logged every ~10 s only while active)
struct Telemetry {
    uint64_t last_log_ms = 0;
    uint32_t last_chunks = 0;
    uint32_t last_auto_layers = 0;
    uint32_t last_lt40 = 0;
    uint32_t last_ge40 = 0;
    uint32_t last_work_types = 0;
    float min_orig_auto = 9999.0f;
    float max_orig_auto = 0.0f;
    float max_scaled_auto = 0.0f;
    uint32_t peak_sub_tiles = 0;
    uint32_t peak_staging_bytes = 0;
    uint32_t peak_staging_slots = 0;
    uint32_t peak_pool_used = 0;
    bool staging_valid = false;
    bool pool_valid = false;
};
Telemetry g_tel;

inline uint64_t steady_ms() {
    using namespace std::chrono;
    return static_cast<uint64_t>(duration_cast<milliseconds>(steady_clock::now().time_since_epoch()).count());
}

// Cheap address plausibility check without calling VirtualQuery() / nxrt::mem::is_mapped().
// All Switch guest memory (alias/VAMM, main/sdk images, heap, stacks) lives below 0x8000000000.
inline bool plausible_ptr(uint64_t va, uint64_t align_mask = 7ULL) {
    return va >= 0x10000000ULL && va < 0x8000000000ULL && (va & align_mask) == 0;
}

template <typename T>
inline T read_guest(uint64_t va) {
    T v{};
    std::memcpy(&v, reinterpret_cast<const void*>(static_cast<uintptr_t>(va)), sizeof(T));
    return v;
}

template <typename T>
inline void write_guest(uint64_t va, T v) {
    std::memcpy(reinterpret_cast<void*>(static_cast<uintptr_t>(va)), &v, sizeof(T));
}

inline bool float_eq(float a, float b) {
    return std::fabs(a - b) <= 1e-4f;
}

float sanitize_mult(double raw) {
    if (!std::isfinite(raw) || raw <= 1.01) return 1.0f;
    const float m = static_cast<float>(raw);
    return std::clamp(m, kMinMult, kMaxMult);
}

// Native ScnRender + 0x1cd48 additive bias (meters) for MpfWork wildflowers/shrubs:
//   1.00x -> +0.0 m (stock)
//   1.25x -> +8.0 m
//   1.50x -> +16.0 m
float work_bias_for(float mult) {
    if (mult <= 1.001f) return 0.0f;
    return std::clamp((mult - 1.0f) * 32.0f, 0.0f, 16.0f);
}

float scale_auto_dist(float orig_dist, float mult) {
    if (mult <= 1.001f) return orig_dist;
    const float scaled = orig_dist * mult;
    if (orig_dist < kLt40Split) {
        return std::min(scaled, kLt40MaxScaled);
    }
    return std::min(scaled, kGe40MaxScaled);
}

float scale_work_dist(float orig_dist, float mult) {
    if (mult <= 1.001f) return orig_dist;
    return std::min(orig_dist * mult, kWorkMaxScaled);
}

void reset_telemetry_peaks() {
    g_tel.peak_sub_tiles = 0;
    g_tel.peak_staging_bytes = 0;
    g_tel.peak_staging_slots = 0;
    g_tel.peak_pool_used = 0;
}

void prune_stale_arrays(std::unordered_map<uint64_t, TrackedArray>& map, uint64_t now_frame) {
    for (auto it = map.begin(); it != map.end();) {
        if (now_frame > it->second.last_seen_frame + 120ULL) {
            it = map.erase(it);
        } else {
            ++it;
        }
    }
}

void invalidate_auto_cam_cache(uint64_t mpf_auto_va, uint32_t layer_cnt) {
    const uint64_t cam_va = read_guest<uint64_t>(mpf_auto_va + kOffAutoLastCam);
    if (!plausible_ptr(cam_va, 3ULL)) return;
    // Writing a far sentinel into last_cam_xz forces 0x1022160 / 0x1022d00 / 0x1023840 to rebuild on this frame.
    constexpr float kResetCoord = -99999.0f;
    for (uint32_t i = 0; i < layer_cnt; ++i) {
        write_guest<float>(cam_va + static_cast<uint64_t>(i) * kStrideAutoLastCam, kResetCoord);
    }
}

void apply_scn_render_bias(uint64_t scn_va, float mult) {
    if (!plausible_ptr(scn_va)) return;
    const uint64_t bias_va = scn_va + kOffScnRenderMpfWorkBias;
    const float cur = read_guest<float>(bias_va);
    if (!std::isfinite(cur) || std::fabs(cur) > 500.0f) return;

    if (!g_scn_bias_tracked || !float_eq(cur, g_scn_bias_written)) {
        // First sight or the game itself updated ScnRender+0x1cd48 (via 0xfc5c40): capture new stock base.
        g_scn_bias_base = cur;
        g_scn_bias_tracked = true;
    }

    const float want = g_scn_bias_base + work_bias_for(mult);
    if (!float_eq(cur, want)) {
        write_guest<float>(bias_va, want);
    }
    g_scn_bias_written = want;
}

void restore_scn_render_bias(uint64_t scn_va) {
    if (!g_scn_bias_tracked || !plausible_ptr(scn_va)) {
        g_scn_bias_tracked = false;
        return;
    }
    const uint64_t bias_va = scn_va + kOffScnRenderMpfWorkBias;
    const float cur = read_guest<float>(bias_va);
    if (std::isfinite(cur) && float_eq(cur, g_scn_bias_written)) {
        write_guest<float>(bias_va, g_scn_bias_base);
    }
    g_scn_bias_tracked = false;
    g_scn_bias_base = 0.0f;
    g_scn_bias_written = 0.0f;
}

bool sample_pool_free_bytes(uint64_t mgr_va, uint32_t* out_free_bytes) {
    if (!plausible_ptr(mgr_va)) return false;
    const uint64_t pool_base = read_guest<uint64_t>(mgr_va + kOffAutoMgrPoolBase);
    if (!plausible_ptr(pool_base, 15ULL)) return false;
    const uint64_t pool_end = pool_base + kStockAutoPoolBytes;

    uint64_t blk = read_guest<uint64_t>(mgr_va + kOffAutoMgrFreeHead);
    uint32_t total_free = 0;
    for (int hop = 0; hop < 64 && blk != 0; ++hop) {
        if (blk < pool_base || blk + 0x38ULL > pool_end || (blk & 7ULL) != 0) return false;
        const uint32_t sz = read_guest<uint32_t>(blk + 0x1cULL);
        if (sz > kStockAutoPoolBytes) return false;
        total_free += sz;
        if (total_free > kStockAutoPoolBytes) {
            total_free = kStockAutoPoolBytes;
            break;
        }
        const uint64_t next = read_guest<uint64_t>(blk + 0x28ULL);
        if (next == blk) break;
        blk = next;
    }
    *out_free_bytes = total_free;
    return true;
}

bool sample_staging_vb(uint64_t scn_va, uint32_t* out_bytes, uint32_t* out_slots) {
    if (!plausible_ptr(scn_va)) return false;
    const uint64_t drmdo_va = read_guest<uint64_t>(scn_va + kOffScnRenderDrMdo);
    if (!plausible_ptr(drmdo_va)) return false;
    const uint64_t vb_va = read_guest<uint64_t>(drmdo_va + kOffDrMdoStagingVb);
    if (!plausible_ptr(vb_va)) return false;

    const uint32_t cap = read_guest<uint32_t>(vb_va + 0x00ULL);
    const uint32_t max_slots = read_guest<uint32_t>(vb_va + 0x04ULL);
    if (cap != kStockStagingVbCap || max_slots != kStockStagingVbSlots) return false;

    *out_slots = read_guest<uint32_t>(vb_va + 0x08ULL);
    *out_bytes = read_guest<uint32_t>(vb_va + 0x0cULL);
    return true;
}

void process_mpf_list(uint64_t ctl_va, float mult, bool force_regen, uint64_t* out_mgr_va) {
    uint64_t node = read_guest<uint64_t>(ctl_va + kOffSeamAllMpfList);
    uint32_t chunks = 0;
    uint32_t auto_layers_total = 0;
    uint32_t lt40_cnt = 0;
    uint32_t ge40_cnt = 0;
    uint32_t work_types_total = 0;
    float min_orig = 9999.0f;
    float max_orig = 0.0f;
    float max_scaled = 0.0f;

    for (int hop = 0; hop < 64 && plausible_ptr(node); ++hop) {
        const uint64_t next = read_guest<uint64_t>(node + kOffMpfNext);
        // Match DrMdoCtlSeamAll::updateMpf (0x1057068): skip nodes whose async MPF payload is not loaded yet.
        if (!plausible_ptr(read_guest<uint64_t>(node + kOffMpfLoaded), 3ULL)) {
            if (next == node) break;
            node = next;
            continue;
        }
        ++chunks;

        if (out_mgr_va && *out_mgr_va == 0) {
            const uint64_t mgr = read_guest<uint64_t>(node + kOffMpfAutoMgr);
            if (plausible_ptr(mgr)) *out_mgr_va = mgr;
        }

        const int32_t sub_tiles = read_guest<int32_t>(node + kOffMpfSubTileCnt);
        if (sub_tiles > 0 && static_cast<uint32_t>(sub_tiles) <= 32u) {
            g_tel.peak_sub_tiles = std::max(g_tel.peak_sub_tiles, static_cast<uint32_t>(sub_tiles));
        }

        // 1. Procedural grass carpet (DrMdoCtlMpfAuto at node + 0xd8)
        const uint64_t auto_va = read_guest<uint64_t>(node + kOffMpfAuto);
        if (plausible_ptr(auto_va)) {
            const uint64_t hdr_va = read_guest<uint64_t>(auto_va + kOffAutoHdr);
            const uint64_t layers_va = read_guest<uint64_t>(auto_va + kOffAutoLayers);
            if (plausible_ptr(hdr_va, 3ULL) && plausible_ptr(layers_va, 3ULL)) {
                const int32_t raw_cnt = read_guest<int32_t>(hdr_va);
                if (raw_cnt > 0 && raw_cnt <= 64) {
                    const uint32_t cnt = static_cast<uint32_t>(raw_cnt);
                    auto& tr = g_auto_arrays[layers_va];
                    if (tr.count != cnt) {
                        tr.count = cnt;
                        tr.orig.assign(cnt, 0.0f);
                        tr.written.assign(cnt, -1.0f);
                    }
                    tr.last_seen_frame = g_frame_seq;

                    bool any_changed = false;
                    for (uint32_t i = 0; i < cnt; ++i) {
                        const uint64_t dist_va = layers_va + static_cast<uint64_t>(i) * kStrideAutoLayer + kOffAutoLayerDist;
                        const float cur = read_guest<float>(dist_va);
                        if (!std::isfinite(cur) || cur <= 0.5f || cur > 500.0f) continue;

                        if (tr.written[i] < 0.0f || !float_eq(cur, tr.written[i])) {
                            tr.orig[i] = cur;
                        }
                        const float orig_d = tr.orig[i];
                        const float want = scale_auto_dist(orig_d, mult);
                        if (!float_eq(cur, want)) {
                            write_guest<float>(dist_va, want);
                            any_changed = true;
                        }
                        tr.written[i] = want;

                        ++auto_layers_total;
                        if (orig_d < kLt40Split) ++lt40_cnt;
                        else ++ge40_cnt;
                        min_orig = std::min(min_orig, orig_d);
                        max_orig = std::max(max_orig, orig_d);
                        max_scaled = std::max(max_scaled, want);
                    }
                    if (force_regen || any_changed) {
                        invalidate_auto_cam_cache(auto_va, cnt);
                    }
                }
            }
        }

        // 2. Hand-placed wildflowers / shrubs / bushes (DrMdoCtlMpfWork at node + 0xe0)
        const uint64_t work_va = read_guest<uint64_t>(node + kOffMpfWork);
        const int16_t raw_type_cnt = read_guest<int16_t>(node + kOffMpfTypeCnt);
        if (plausible_ptr(work_va) && raw_type_cnt > 0 && raw_type_cnt <= 512) {
            const uint64_t types_va = read_guest<uint64_t>(work_va + kOffWorkTypes);
            if (plausible_ptr(types_va, 3ULL)) {
                const uint32_t cnt = static_cast<uint32_t>(raw_type_cnt);
                auto& tr = g_work_arrays[types_va];
                if (tr.count != cnt) {
                    tr.count = cnt;
                    tr.orig.assign(cnt, 0.0f);
                    tr.written.assign(cnt, -1.0f);
                }
                tr.last_seen_frame = g_frame_seq;

                for (uint32_t i = 0; i < cnt; ++i) {
                    const uint64_t dist_va = types_va + static_cast<uint64_t>(i) * kStrideWorkType + kOffWorkTypeDist;
                    const float cur = read_guest<float>(dist_va);
                    if (!std::isfinite(cur) || cur <= 0.5f || cur > 500.0f) continue;

                    if (tr.written[i] < 0.0f || !float_eq(cur, tr.written[i])) {
                        tr.orig[i] = cur;
                    }
                    const float want = scale_work_dist(tr.orig[i], mult);
                    if (!float_eq(cur, want)) {
                        write_guest<float>(dist_va, want);
                    }
                    tr.written[i] = want;
                    ++work_types_total;
                }
            }
        }

        if (next == node) break;
        node = next;
    }

    g_tel.last_chunks = chunks;
    g_tel.last_auto_layers = auto_layers_total;
    g_tel.last_lt40 = lt40_cnt;
    g_tel.last_ge40 = ge40_cnt;
    g_tel.last_work_types = work_types_total;
    g_tel.min_orig_auto = (auto_layers_total > 0) ? min_orig : 0.0f;
    g_tel.max_orig_auto = max_orig;
    g_tel.max_scaled_auto = max_scaled;
}

void wrap_seam_all_update(::Ctx* c) {
    // Fast path for Original (1.0x): two instructions and straight to stock code.
    const float req_mult = g_target_mult.load(std::memory_order_relaxed);
    const uint32_t req_epoch = g_config_epoch.load(std::memory_order_relaxed);
    if (req_mult <= 1.001f && !g_any_modified) {
        g_orig_seam_all_update(c);
        return;
    }

    ++g_frame_seq;
    const uint64_t ctl_va = c->x[0];
    uint64_t scn_va = 0;
    if (plausible_ptr(ctl_va)) {
        scn_va = read_guest<uint64_t>(ctl_va + kOffSeamAllScnRender);
    }
    if (!plausible_ptr(scn_va) && g_main_base != 0) {
        scn_va = read_guest<uint64_t>(g_main_base + kRvaScnRenderGlobal);
    }

    // Re-arm safety guard whenever the user explicitly changes the setting in F1.
    const bool user_changed = (req_epoch != g_seen_epoch);
    if (user_changed) {
        g_seen_epoch = req_epoch;
        g_guard_tripped = false;
    }

    const float eff_mult = g_guard_tripped ? 1.0f : req_mult;
    const bool mode_changed = !float_eq(eff_mult, g_applied_mult);
    uint64_t mgr_va = 0;

    if (eff_mult <= 1.001f) {
        // Restore every modified live chunk back to its exact stock values, then return to zero-overhead mode.
        if (plausible_ptr(ctl_va)) {
            process_mpf_list(ctl_va, 1.0f, true, &mgr_va);
        }
        restore_scn_render_bias(scn_va);
        g_auto_arrays.clear();
        g_work_arrays.clear();
        g_any_modified = false;
        g_applied_mult = 1.0f;
        reset_telemetry_peaks();
        NXLOG_I(kTag, "restored to Original (1.0x)%s (zero-overhead path active)",
                g_guard_tripped ? " [safety guard]" : "");
        g_orig_seam_all_update(c);
        return;
    }

    // Active mode (1.25x or 1.5x): patch live MPF arrays + native ScnRender bias before the engine runs its update.
    if (plausible_ptr(ctl_va)) {
        process_mpf_list(ctl_va, eff_mult, mode_changed, &mgr_va);
    }
    apply_scn_render_bias(scn_va, eff_mult);
    g_any_modified = true;

    if (mode_changed) {
        g_applied_mult = eff_mult;
        reset_telemetry_peaks();
        g_tel.last_log_ms = 0;   // Emit an immediate status line on the new setting.
    }
    if ((g_frame_seq & 255ULL) == 0) {
        prune_stale_arrays(g_auto_arrays, g_frame_seq);
        prune_stale_arrays(g_work_arrays, g_frame_seq);
    }

    // Run XC3's stock DrMdoCtlSeamAll::update.
    g_orig_seam_all_update(c);

    // Post-update stock-buffer monitoring & emergency guard (only runs while grass_distance > 1.0x).
    uint32_t vb_bytes = 0, vb_slots = 0;
    const bool have_vb = sample_staging_vb(scn_va, &vb_bytes, &vb_slots);
    if (have_vb) {
        g_tel.staging_valid = true;
        g_tel.peak_staging_bytes = std::max(g_tel.peak_staging_bytes, vb_bytes);
        g_tel.peak_staging_slots = std::max(g_tel.peak_staging_slots, vb_slots);
    }

    uint32_t pool_free = kStockAutoPoolBytes;
    const bool have_pool = (mgr_va != 0) && sample_pool_free_bytes(mgr_va, &pool_free);
    if (have_pool) {
        g_tel.pool_valid = true;
        const uint32_t used = (pool_free <= kStockAutoPoolBytes) ? (kStockAutoPoolBytes - pool_free) : 0u;
        g_tel.peak_pool_used = std::max(g_tel.peak_pool_used, used);
    }

    // Safety guard: automatically drop back to 1.0x before any non-bounds-checked Switch-1 buffer can overflow.
    if ((have_vb && (vb_bytes >= kGuardStagingBytes || vb_slots >= kGuardStagingSlots)) ||
        (have_pool && pool_free < kGuardPoolMinFree)) {
        g_guard_tripped = true;
        NXLOG_W(kTag,
                "safety guard triggered at %.2fx (staging_vb=%u/%u KiB, slots=%u/%u, pool_free=%u/%u KiB) -> reverting to 1.0x",
                eff_mult, vb_bytes / 1024u, kStockStagingVbCap / 1024u, vb_slots, kStockStagingVbSlots,
                pool_free / 1024u, kStockAutoPoolBytes / 1024u);
        return;
    }

    // Lightweight periodic telemetry (~1 line every 10 s while active).
    const uint64_t now_ms = steady_ms();
    if (g_tel.last_log_ms == 0 || (now_ms - g_tel.last_log_ms) >= 10000ULL) {
        g_tel.last_log_ms = now_ms;
        NXLOG_I(kTag,
                "active=%.2fx bias=+%.0fm | chunks=%u auto=%u (lt40=%u ge40=%u orig=%.0f..%.0fm->max=%.0fm) work=%u | "
                "peak sub_tiles=%u/%u staging_vb=%u/%u KiB (%u/%u slots%s) pool=%u/%u KiB%s",
                eff_mult, work_bias_for(eff_mult), g_tel.last_chunks, g_tel.last_auto_layers, g_tel.last_lt40,
                g_tel.last_ge40, g_tel.min_orig_auto, g_tel.max_orig_auto, g_tel.max_scaled_auto, g_tel.last_work_types,
                g_tel.peak_sub_tiles, kStockSubTileCap, g_tel.peak_staging_bytes / 1024u, kStockStagingVbCap / 1024u,
                g_tel.peak_staging_slots, kStockStagingVbSlots, g_tel.staging_valid ? "" : " n/a",
                g_tel.peak_pool_used / 1024u, kStockAutoPoolBytes / 1024u, g_tel.pool_valid ? "" : " n/a");
        reset_telemetry_peaks();
    }
}

void on_f1_change() {
    sync_config();
}

constexpr nxrt::play::GameChoiceOption kGrassOpts[] = {
    {"1.0", "原版 (1.0x，零开销)", "Original (1.0x, stock)"},
    {"1.25", "1.25x (推荐，轻度增加草地/花卉)", "1.25x (Mild, recommended)"},
    {"1.5", "1.5x (中度增加草地/花卉)", "1.5x (Medium)"},
};

constexpr nxrt::play::GameChoice kGrassChoices[] = {
    {
        "xc3_grass_dist", "xc3", "grass_distance", "graphics", "1.0",
        "草地与植被渲染距离", "Grass & foliage distance",
        "适度提高已加载区块内草地、野花与灌木的显示距离（实时生效，写入 nxrt.ini）。"
        "「原版 (1.0x)」完全不修改内存、零额外 CPU/GPU 开销；1.25x / 1.5x 在不超出 Switch 原版缓冲上限的前提下减少近处草地突现。",
        "Conservatively extends procedural grass, wildflowers and shrubs inside active chunks (applies live, saved to nxrt.ini). "
        "Original (1.0x) has zero overhead and restores exact stock values; 1.25x / 1.5x reduce nearby pop-in while staying safely within stock Switch buffers.",
        kGrassOpts, static_cast<unsigned>(sizeof(kGrassOpts) / sizeof(kGrassOpts[0])),
        &on_f1_change,
    },
};

}  // namespace

void sync_config() {
    const float prev = g_target_mult.load(std::memory_order_relaxed);
    const float next = sanitize_mult(nxrt::config_get_double("xc3", "grass_distance", 1.0));
    g_target_mult.store(next, std::memory_order_relaxed);
    g_config_epoch.fetch_add(1u, std::memory_order_relaxed);
    if (!float_eq(prev, next)) {
        NXLOG_I(kTag, "config updated: grass_distance=%.2fx (bias=+%.0fm)", next, work_bias_for(next));
    }
}

float target_multiplier() {
    return g_target_mult.load(std::memory_order_relaxed);
}

const nxrt::play::GameChoice* f1_choices(unsigned* count) {
    if (count) *count = static_cast<unsigned>(sizeof(kGrassChoices) / sizeof(kGrassChoices[0]));
    return kGrassChoices;
}

void arm(uint64_t main_base) {
    g_main_base = main_base;
    sync_config();

    const uint64_t fn_va = main_base + kRvaSeamAllUpdate;
    // Verify XC3 3.0.0 fingerprint (DrMdoCtlSeamAll::update starts with pacibsp) before wrapping.
    const uint32_t insn = read_guest<uint32_t>(fn_va);
    if (insn != kPacibspInsn) {
        NXLOG_I(kTag, "main+0x%llx fingerprint 0x%08x != pacibsp; grass hook skipped",
                static_cast<unsigned long long>(kRvaSeamAllUpdate), insn);
        return;
    }

    g_orig_seam_all_update = nxrt::fn_lookup(fn_va);
    if (!g_orig_seam_all_update) {
        NXLOG_W(kTag, "main+0x%llx not found in fn table; grass hook skipped",
                static_cast<unsigned long long>(kRvaSeamAllUpdate));
        return;
    }

    nxrt::fn_register(fn_va, wrap_seam_all_update);
    const float m = g_target_mult.load(std::memory_order_relaxed);
    NXLOG_I(kTag, "armed on DrMdoCtlSeamAll::update (main+0x%llx), grass_distance=%.2fx (%s)",
            static_cast<unsigned long long>(kRvaSeamAllUpdate), m,
            m <= 1.001f ? "Original / zero-overhead" : "active");
}

}  // namespace xc3::grass
