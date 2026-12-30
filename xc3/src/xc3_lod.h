// SPDX-License-Identifier: GPL-3.0-or-later
// Live Model, Static Map (ScnObjMap), BVH, and DrMdo Streaming LOD & Draw Distance Enhancement for XC3 (Switch 2 Edition 3.0.0).
// Hooks only virtual dispatch entries via nxrt::fn_register() so zero re-lifting of xc3_main.dll is required.
#pragma once

#include <cstdint>

namespace nxrt::play {
struct GameChoice;
}

namespace xc3::lod {

// Arm fingerprint-verified virtual wrappers on DrMdoCtlSeamAll::update (main+0x104d280) and ScnObjModel::update (main+0x1041580).
// Safe to call unconditionally: skips arming if the main binary's instructions do not match XC3 3.0.0.
void arm_xc3_lod(uint64_t main_base);

// Reload [xc3] lod_dist_mult and [xc3] lod_smart_cap from nxrt.ini and mark active tables for immediate live update.
void sync_config();

// Live F1 Graphics menu choices ([xc3] lod_dist_mult and [xc3] lod_smart_cap).
const nxrt::play::GameChoice* f1_choices(unsigned* count);

}  // namespace xc3::lod
