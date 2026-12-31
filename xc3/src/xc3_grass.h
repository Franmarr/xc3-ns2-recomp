// SPDX-License-Identifier: GPL-3.0-or-later
// Conservative live Grass & Foliage Distance extension for XC3 NS2 (3.0.0) without re-lifting xc3_main.dll.
//
// Design guarantees:
//   - Defaults to 1.0x (Original): executes a single atomic check per frame (~0 ns overhead, zero extra RAM/VRAM).
//   - Never calls nxrt::mem::is_mapped() / VirtualQuery() in the per-frame hook.
//   - Keeps <40 m procedural grass layers below 39.5 m so they never flip dispatch modes (lt40 <-> ge40) or leave sticky
//     flags in auto->flags (+0x6c), ensuring bit-exact restoration when returning to Original (1.0x).
//   - Tracks stock fixed Switch-1 buffers (10 sub-tile slots, 512 KiB/frame DrMdo staging VB, 2.75 MiB MpfAutoMgr pool)
//     and automatically throttles back to 1.0x if any buffer approaches its safety ceiling.
#pragma once

#include <cstdint>

namespace nxrt::play {
struct GameChoice;
}

namespace xc3::grass {

// Arm the virtual hook on DrMdoCtlSeamAll::update (main + 0x104d280) after verifying the 3.0.0 binary fingerprint.
void arm(uint64_t main_base);

// Reload [xc3] grass_distance from nxrt.ini / environment (safe to call from the F1 UI thread; applies on next frame).
void sync_config();

// Current active target multiplier (1.0f = stock/Original, clamped to [1.0f, 1.5f]).
float target_multiplier();

// F1 Graphics menu choice descriptors (live, persisted to [xc3] grass_distance in nxrt.ini).
const nxrt::play::GameChoice* f1_choices(unsigned* count);

}  // namespace xc3::grass
