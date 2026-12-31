// SPDX-License-Identifier: GPL-2.0-or-later
#pragma once
#include <algorithm>
#include <array>
#include <atomic>
#include <cstdint>
#include <cmath>
#include <cstdio>
#include <cstdlib>

namespace Vulkan::SceneResolution {
// The game's scene size: 1920x1080, or BB_MLB_RES=WxH (runtime_display.c gives MLB another size, e.g.
// an ultrawide shape). Size{} is this native size everywhere below.
struct NativeDims {
    uint32_t width, height;
};
inline std::array<std::atomic<uint32_t>, 2>& NativeStorage() {
    static std::array<std::atomic<uint32_t>, 2> dims{1920u, 1080u};
    static const bool init = [&] {
        const char* env = std::getenv("BB_MLB_RES");
        unsigned w = 0, h = 0;
        if (env && std::sscanf(env, "%ux%u", &w, &h) == 2 && w >= 640 && h >= 360 && w <= 7680 &&
            h <= 4320) {
            dims[0].store((w + 4) & ~7u, std::memory_order_relaxed);
            dims[1].store((h + 4) & ~7u, std::memory_order_relaxed);
        }
        return true;
    }();
    (void)init;
    return dims;
}
inline NativeDims Native() {
    auto& d = NativeStorage();
    return {d[0].load(std::memory_order_relaxed), d[1].load(std::memory_order_relaxed)};
}
inline bool SetNative(uint32_t w, uint32_t h) {
    if (w < 640 || h < 360 || w > 7680 || h > 4320) return false;
    auto& d = NativeStorage();
    const uint32_t pw = d[0].exchange(w, std::memory_order_relaxed);
    const uint32_t ph = d[1].exchange(h, std::memory_order_relaxed);
    return pw != w || ph != h;
}
struct Size {
    uint32_t width = Native().width, height = Native().height;
    bool operator==(const Size&) const = default;
};
inline Size ForPreset(int preset, Size output = {}) {
    // Even dimensions for half-resolution effects; match the preset labels exactly.
    constexpr std::array<double, 5> scales{1.0, 1.5, 1.7, 2.0, 3.0};
    const double scale = scales[std::clamp(preset, 0, 4)];
    return {uint32_t(std::max(1l, std::lround(output.width / scale / 2)) * 2),
            uint32_t(std::max(1l, std::lround(output.height / scale / 2)) * 2)};
}
inline Size ForScale(int percent, Size output = {}) {
    // Multiples of 8: the half-resolution chain (and its mips) stays even.
    return {uint32_t(std::max(1l, std::lround(output.width * percent / 800.0)) * 8),
            uint32_t(std::max(1l, std::lround(output.height * percent / 800.0)) * 8)};
}
// bbport BB_RENDER_SCALE=<percent 25-99> or <W>x<H> (even, below the native size): the native scene
// renders at that size and FSR 1 (EASU + RCAS) rebuilds it before the game's final composite
// (SceneTargets::UpscaleColors). For games without a temporal upscaler hook (MLB). Unset, 100 or
// the native size: native.
struct SpatialConfig {
    enum class Kind { None, Fixed, Percent } kind = Kind::None;
    uint32_t a = 0, b = 0;
};
inline const SpatialConfig& GetSpatialConfig() {
    static const SpatialConfig cfg = [] {
        const char* env = std::getenv("BB_RENDER_SCALE");
        if (!env || !env[0]) return SpatialConfig{};
        unsigned w = 0, h = 0;
        if (std::sscanf(env, "%ux%u", &w, &h) == 2) {
            if (w >= 480 && h >= 270 && w <= 3840 && h <= 2160 && w % 2 == 0 && h % 2 == 0) {
                return SpatialConfig{SpatialConfig::Kind::Fixed, w, h};
            }
            return SpatialConfig{};
        }
        const int percent = std::atoi(env);
        if (percent >= 25 && percent < 100) {
            return SpatialConfig{SpatialConfig::Kind::Percent, uint32_t(percent), 0};
        }
        return SpatialConfig{};
    }();
    return cfg;
}
inline Size SpatialSize() {
    const auto& cfg = GetSpatialConfig();
    if (cfg.kind == SpatialConfig::Kind::Fixed) return Size{cfg.a, cfg.b};
    if (cfg.kind == SpatialConfig::Kind::Percent) return ForScale(int(cfg.a));
    return Size{};
}
inline bool SpatialScaling() {
    return GetSpatialConfig().kind != SpatialConfig::Kind::None && SpatialSize() != Size{};
}
constexpr uint32_t Pack(Size size) { return size.width | (size.height << 16); }
constexpr Size Unpack(uint32_t packed) {
    return packed ? Size{packed & 65535u, packed >> 16} : Size{};
}
// SPIR-V FragCoord scaling multiplies by (1920 / dim_x, 1080 / dim_y). Express the active
// scene/native ratio in that 1920x1080 coordinate basis so cached and newly compiled shaders
// map reduced/supersampled FragCoord back to the current Native() dimensions accurately.
inline uint32_t PackForFragCoord(Size size) {
    const auto native = Native();
    if (size.width == native.width && size.height == native.height) return 0;
    const uint32_t ew =
        std::max(1u, uint32_t(std::lround(1920.0 * double(size.width) / double(native.width))));
    const uint32_t eh =
        std::max(1u, uint32_t(std::lround(1080.0 * double(size.height) / double(native.height))));
    return ew | (eh << 16);
}
// A proxy and the guest-size image hold the same logical surface. Native shader reads
// need a resolve after proxy writes; native writes invalidate the cached proxy.
struct Coherence {
    bool valid = false, dirty = false;
    void ProxyWrite() { valid = dirty = true; }
    void CopiedToProxy() { valid = true; dirty = false; }
    void Resolved() { dirty = false; }
    void NativeWrite() { valid = dirty = false; }
};
} // namespace Vulkan::SceneResolution
