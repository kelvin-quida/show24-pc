// SPDX-License-Identifier: GPL-2.0-or-later
#include "video_core/renderer_vulkan/vk_fsr4.h"

#include <algorithm>
#include <cstdio>
#include <cstdlib>
#include <deque>
#include <filesystem>
#include <fstream>
#include <string>
#include <utility>
#include <vector>

#ifdef _WIN32
#include <windows.h>
#endif

#include "ffx_vk_fsr4_v07.h"
#include "ffx_vk_fsr4_v07_assets.h"
#include "usvk_fsr4.h"
#include "bbport_settings.h"
#include "video_core/renderer_vulkan/fsr411/fsr411.h"
#include "video_core/renderer_vulkan/vk_instance.h"
#include "video_core/renderer_vulkan/vk_scheduler.h"

namespace Vulkan {

namespace {

std::string AssetDir() {
    if (const char* dir = std::getenv("BB_FSR4_DIR"); dir && dir[0]) {
        return dir;
    }
    static const std::string resolved = []() -> std::string {
        std::error_code ec;
        const auto is_valid = [&](const std::filesystem::path& p) {
            return std::filesystem::is_directory(p, ec) &&
                   std::filesystem::exists(p / "rcas.spv", ec);
        };
        if (is_valid("fsr4_shaders")) {
            return "fsr4_shaders";
        }
#ifdef _WIN32
        char buf[MAX_PATH] = {};
        HMODULE hm = nullptr;
        if (GetModuleHandleExA(GET_MODULE_HANDLE_EX_FLAG_FROM_ADDRESS |
                                   GET_MODULE_HANDLE_EX_FLAG_UNCHANGED_REFCOUNT,
                               reinterpret_cast<LPCSTR>(&AssetDir), &hm) &&
            GetModuleFileNameA(hm, buf, MAX_PATH) > 0) {
            const std::filesystem::path dll_dir = std::filesystem::path(buf).parent_path();
            for (const auto& cand : {dll_dir / "fsr4_shaders", dll_dir.parent_path() / "fsr4_shaders"}) {
                if (is_valid(cand)) {
                    return cand.generic_string();
                }
            }
        }
        if (GetModuleFileNameA(nullptr, buf, MAX_PATH) > 0) {
            const std::filesystem::path exe_dir = std::filesystem::path(buf).parent_path();
            for (const auto& cand : {exe_dir / "bbgpu" / "fsr4_shaders", exe_dir / "fsr4_shaders"}) {
                if (is_valid(cand)) {
                    return cand.generic_string();
                }
            }
        }
#endif
        return "fsr4_shaders";
    }();
    return resolved;
}

bool ReadFile(const std::string& path, std::vector<u8>& data) {
    std::ifstream file(path, std::ios::binary | std::ios::ate);
    if (!file) {
        return false;
    }
    data.resize(size_t(file.tellg()));
    file.seekg(0);
    return bool(file.read(reinterpret_cast<char*>(data.data()), std::streamsize(data.size())));
}

std::string LiteAssetDir() {
    if (const char* dir = std::getenv("BB_FSR4_LITE_DIR"); dir && dir[0]) {
        return dir;
    }
    static const std::string resolved = []() -> std::string {
        std::error_code ec;
        const auto is_valid = [&](const std::filesystem::path& p) {
            return std::filesystem::is_directory(p, ec) &&
                   std::filesystem::exists(p / "rcas_412.spv", ec);
        };
        if (is_valid("fsr4_lite_shaders")) {
            return "fsr4_lite_shaders";
        }
#ifdef _WIN32
        char buf[MAX_PATH] = {};
        HMODULE hm = nullptr;
        if (GetModuleHandleExA(GET_MODULE_HANDLE_EX_FLAG_FROM_ADDRESS |
                                   GET_MODULE_HANDLE_EX_FLAG_UNCHANGED_REFCOUNT,
                               reinterpret_cast<LPCSTR>(&LiteAssetDir), &hm) &&
            GetModuleFileNameA(hm, buf, MAX_PATH) > 0) {
            const std::filesystem::path dll_dir = std::filesystem::path(buf).parent_path();
            for (const auto& cand : {dll_dir / "fsr4_lite_shaders", dll_dir.parent_path() / "fsr4_lite_shaders"}) {
                if (is_valid(cand)) {
                    return cand.generic_string();
                }
            }
        }
        if (GetModuleFileNameA(nullptr, buf, MAX_PATH) > 0) {
            const std::filesystem::path exe_dir = std::filesystem::path(buf).parent_path();
            for (const auto& cand : {exe_dir / "bbgpu" / "fsr4_lite_shaders", exe_dir / "fsr4_lite_shaders"}) {
                if (is_valid(cand)) {
                    return cand.generic_string();
                }
            }
        }
#endif
        return "fsr4_lite_shaders";
    }();
    return resolved;
}

std::string LiteResolvePath(const std::string& base, const char* rel) {
    std::string name = rel ? rel : "";
    constexpr std::string_view prefix = "fsr4_shaders/";
    if (name.starts_with(prefix)) {
        name.erase(0, prefix.size());
    }
    return base + "/" + name;
}

bool LiteReadBinary(void* user, const char* rel, uint8_t** out_bytes, size_t* out_size) {
    if (!user || !rel || !out_bytes || !out_size) {
        return false;
    }
    *out_bytes = nullptr;
    *out_size = 0;
    const std::string path = LiteResolvePath(*static_cast<const std::string*>(user), rel);
    std::ifstream file(path, std::ios::binary | std::ios::ate);
    if (!file) {
        return false;
    }
    const std::streamsize sz = file.tellg();
    if (sz <= 0) {
        return false;
    }
    auto* buf = static_cast<uint8_t*>(std::malloc(size_t(sz)));
    if (!buf) {
        return false;
    }
    file.seekg(0);
    if (!file.read(reinterpret_cast<char*>(buf), sz)) {
        std::free(buf);
        return false;
    }
    *out_bytes = buf;
    *out_size = size_t(sz);
    return true;
}

void LiteFreeBinary(void*, uint8_t* bytes) {
    std::free(bytes);
}

bool LiteFileExists(void* user, const char* rel) {
    if (!user || !rel) {
        return false;
    }
    std::error_code ec;
    const std::string path = LiteResolvePath(*static_cast<const std::string*>(user), rel);
    return std::filesystem::is_regular_file(path, ec);
}

UsVkQualityPreset LiteQualityPreset(int preset) {
    switch (preset) {
    case 0:
        return USVK_QUALITY_NATIVE_AA;
    case 1:
        return USVK_QUALITY_QUALITY;
    case 2:
        return USVK_QUALITY_BALANCED;
    case 3:
        return USVK_QUALITY_PERFORMANCE;
    default:
        return USVK_QUALITY_ULTRA_PERFORMANCE;
    }
}

FfxFsr4ModelPreset ModelPreset(int preset) {
    switch (preset) {
    case 0:
        return FFX_FSR4_MODEL_PRESET_NATIVE_AA;
    case 1:
        return FFX_FSR4_MODEL_PRESET_QUALITY;
    case 2:
        return FFX_FSR4_MODEL_PRESET_BALANCED;
    case 3:
        return FFX_FSR4_MODEL_PRESET_PERFORMANCE;
    default:
        return FFX_FSR4_MODEL_PRESET_ULTRA_PERFORMANCE;
    }
}

} // namespace

struct Fsr4Upscaler::Impl {
    const Instance& instance;
    Scheduler& scheduler;
    std::vector<u8> scratch;
    FfxInterface backend{};
    bool backend_ok = false;
    ffxContext context{};
    bool context_ok = false;
    int model = -1;
    u32 out_width = 0, out_height = 0;
    std::string problem;
    bool fatal = false;
    u64 next_frame_id = 1;
    std::deque<std::pair<u64, u64>> in_flight; ///< provider frame id, scheduler tick
    // bbport: FSR 4.1.1 (upscaler=fsr411): the replay of AMD's 4.1.1 DLL (fsr411/).
    std::unique_ptr<Fsr411::Upscaler> fsr411;
    std::deque<u64> fsr411_ticks; ///< scheduler ticks of its recent frames (constant ring)
    std::string fsr411_described;
    // bbport: FSR 4.1.2 Lite (upscaler=fsr4_lite): AMD's 12-pass INT8 model via usvk_fsr4.
    UsVkFsr4Context* lite_ctx = nullptr;
    int lite_preset = -1;
    u32 lite_out_w = 0, lite_out_h = 0;
    bool lite_sharpen = false;
    bool lite_auto_exposure = true;
    std::deque<std::pair<u64, u64>> lite_in_flight; ///< frame id, scheduler tick
    std::string lite_dir;

    Impl(const Instance& instance_, Scheduler& scheduler_)
        : instance{instance_}, scheduler{scheduler_} {}

    ~Impl() {
        Destroy();
    }

    void DestroyLite(bool recording = false) {
        if (!lite_ctx) {
            return;
        }
        if (recording) {
            scheduler.WaitSubmitted();
        } else {
            scheduler.Finish();
        }
        usvkFsr4Destroy(lite_ctx);
        lite_ctx = nullptr;
        lite_in_flight.clear();
        lite_preset = -1;
        lite_out_w = lite_out_h = 0;
    }

    void RetireLite() {
        if (!lite_ctx) {
            return;
        }
        while (!lite_in_flight.empty() && scheduler.IsFree(lite_in_flight.front().second)) {
            usvkFsr4RetireFrame(lite_ctx, lite_in_flight.front().first);
            lite_in_flight.pop_front();
        }
    }

    /// `recording`: called while a frame's command buffer is being recorded; it is left open
    /// (Finish() would submit it under the caller).
    void Destroy(bool recording = false) {
        DestroyLite(recording);
        if (!backend_ok && !context_ok) {
            return;
        }
        if (recording) {
            scheduler.WaitSubmitted();
        } else {
            scheduler.Finish();
        }
        if (context_ok) {
            ffxFsr4V07DestroyContext(&context, nullptr);
            context_ok = false;
        }
        if (backend_ok) {
            ffxFsr4VkDestroyContext(reinterpret_cast<FfxFsr4VkContext*>(scratch.data()));
            backend_ok = false;
        }
        backend = {};
        in_flight.clear();
        model = -1;
    }

    void Fail(std::string reason, bool permanent) {
        if (problem != reason) {
            std::printf("Upscaler: FSR 4 unavailable: %s\n", reason.c_str());
        }
        problem = std::move(reason);
        fatal |= permanent;
    }

    bool CreateBackend(int preset, u32 ow, u32 oh) {
        FfxFsr4V07AssetSet assets{};
        if (!ffxFsr4V07BuildAssetSet(ModelPreset(preset), ow, oh, &assets)) {
            Fail("output size is not supported by the v07 model", true);
            return false;
        }
        const std::string dir = AssetDir() + "/";
        std::array<std::vector<u8>, FFX_FSR4_VK_PASS_COUNT> code;
        std::vector<u8> initializer, weights;
        // bbport: tools/fsr4_optimize.sh puts fixed or faster passes into opt/ (post through
        // shared memory, pass 11 without out-of-bounds writes); BB_FSR4_OPT=0/1 overrides.
        // AMD's proprietary Vulkan driver (Windows AMDVLK/LLPC) spills 25-35 KB of scratch per
        // thread on the spirv-cross/glslang opt/ shaders (~12x slower), so keep them off there
        // unless explicitly forced with BB_FSR4_OPT=1.
        const char* opt_env = std::getenv("BB_FSR4_OPT");
        const bool default_opt = instance.GetDriverID() != vk::DriverId::eAmdProprietary;
        const bool use_opt = (opt_env && opt_env[0]) ? (opt_env[0] != '0') : default_opt;
        u32 optimized = 0;
        const auto load = [&](const char* name, std::vector<u8>& data) {
            if (use_opt && ReadFile(dir + "opt/" + name, data)) {
                ++optimized;
                return true;
            }
            if (ReadFile(dir + name, data)) {
                return true;
            }
            Fail("missing " + dir + name + " (run tools/fetch_fsr4_assets.sh)", true);
            return false;
        };
        if (!load(assets.pre, code[0])) return false;
        for (u32 pass = 0; pass < FFX_FSR4_MODEL_PASS_COUNT; ++pass) {
            if (!load(assets.model[pass], code[1 + pass])) return false;
        }
        if (!load(assets.post, code[13]) || !load(assets.rcas, code[14]) ||
            !load(assets.spdAutoExposure, code[15]) || !load(assets.initializer, initializer) ||
            !load(assets.prePassWeights, weights)) {
            return false;
        }
        if (initializer.size() != FFX_FSR4_V07_INITIALIZER_BYTES ||
            weights.size() != FFX_FSR4_V07_PRE_PASS_WEIGHTS_BYTES) {
            Fail("model weights have an unexpected size", true);
            return false;
        }
        if (optimized) {
            std::printf("Upscaler: FSR 4, %u passes from %sopt/\n", optimized, dir.c_str());
        } else if (!default_opt && !(opt_env && opt_env[0])) {
            std::printf("Upscaler: FSR 4, skipping opt/ passes on AMD proprietary driver (BB_FSR4_OPT=1 to force)\n");
        }
        static const std::array<std::string, FFX_FSR4_VK_PASS_COUNT> entries = [] {
            std::array<std::string, FFX_FSR4_VK_PASS_COUNT> names;
            names.fill("main");
            for (u32 pass = 1; pass <= FFX_FSR4_MODEL_PASS_COUNT; ++pass) {
                names[pass] = "fsr4_model_v07_i8_pass" + std::to_string(pass);
            }
            return names;
        }();
        FfxFsr4VkCreateInfo ci{};
        ci.device = instance.GetDevice();
        ci.physicalDevice = instance.GetPhysicalDevice();
        for (u32 i = 0; i < FFX_FSR4_VK_PASS_COUNT; ++i) {
            if (code[i].size() % 4) {
                Fail("invalid SPIR-V asset", true);
                return false;
            }
            ci.shaders[i] = {reinterpret_cast<const uint32_t*>(code[i].data()), code[i].size(),
                             entries[i].c_str()};
        }
        ci.modelInitializer = initializer.data();
        ci.modelInitializerSize = initializer.size();
        ci.prePassWeights = weights.data();
        ci.prePassWeightsSize = weights.size();
        scratch.assign(ffxFsr4VkGetScratchMemorySize(), 0);
        ci.scratchBuffer = scratch.data();
        ci.scratchBufferSize = scratch.size();
        if (const VkResult result = ffxFsr4VkCreateContext(&ci, &backend);
            result != VK_SUCCESS) {
            Fail("Vulkan backend creation failed (" + std::to_string(int(result)) + ")", true);
            backend = {};
            return false;
        }
        backend_ok = true;

        ffxCreateContextDescUpscale desc{};
        desc.header.type = FFX_API_CREATE_CONTEXT_DESC_TYPE_UPSCALE;
        desc.flags = FFX_UPSCALE_ENABLE_HIGH_DYNAMIC_RANGE | FFX_UPSCALE_ENABLE_AUTO_EXPOSURE;
        // Any preset's render size fits: the context is not recreated for a size change.
        desc.maxRenderSize = {(ow + 7) & ~7u, (oh + 7) & ~7u};
        desc.maxUpscaleSize = {(ow + 7) & ~7u, (oh + 7) & ~7u};
        ffxFsr4V07SetBackendInterface(&backend);
        const auto created = ffxFsr4V07CreateContext(&context, &desc.header, nullptr);
        ffxFsr4V07SetBackendInterface(nullptr);
        if (created != FFX_API_RETURN_OK) {
            Fail("provider context creation failed (" + std::to_string(created) + ")", true);
            return false;
        }
        context_ok = true;
        model = preset;
        out_width = ow;
        out_height = oh;
        std::printf("Upscaler: FSR 4 v07 INT8 %s model, %s tier, output %ux%u\n",
                    ffxFsr4ModelPresetName(ModelPreset(preset)), assets.tier, ow, oh);
        return true;
    }

    void Retire() {
        while (!in_flight.empty() && scheduler.IsFree(in_flight.front().second)) {
            ffxFsr4VkRetireFrame(&backend, in_flight.front().first);
            in_flight.pop_front();
        }
    }

    VkResult Register(const Image& image, VkAccessFlags access) {
        const FfxFsr4VkExternalImageState state{
            .structSize = sizeof(FfxFsr4VkExternalImageState),
            .image = image.image,
            .view = image.view,
            .layout = VK_IMAGE_LAYOUT_GENERAL,
            .stageMask = VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT,
            .accessMask = access,
            .restoreLayout = VK_IMAGE_LAYOUT_GENERAL,
            .restoreStageMask = VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT,
            .restoreAccessMask = access,
        };
        return ffxFsr4VkSetExternalImageState(&backend, &state);
    }

    bool Record411(const Frame& f) {
        if (!instance.IsFsr411Supported()) {
            Fail("FSR 4.1.1 needs INT8 dot products and VK_VALVE_shader_mixed_float_dot_product", true);
            return false;
        }
        if (!fsr411) {
            const char* env = std::getenv("BB_FSR411_DIR");
            fsr411 = std::make_unique<Fsr411::Upscaler>(instance.GetPhysicalDevice(), instance.GetDevice(),
                                                        env && env[0] ? env : "fsr4_411");
        }
        // Its constant ring holds kFramesInFlight frames: the oldest must be done.
        while (fsr411_ticks.size() >= Fsr411::kFramesInFlight) {
            scheduler.Wait(fsr411_ticks.front());
            fsr411_ticks.pop_front();
        }
        Fsr411::Frame g;
        g.cmdbuf = f.cmdbuf;
        g.color = {f.color.image, f.color.view, f.color.width, f.color.height};
        g.depth = {f.depth.image, f.depth.view, f.depth.width, f.depth.height};
        g.motion = {f.motion.image, f.motion.view, f.motion.width, f.motion.height};
        g.output = {f.output.image, f.output.view, f.output.width, f.output.height};
        g.render_width = f.render_width;
        g.render_height = f.render_height;
        g.ultra_performance = f.preset >= 4;
        g.jitter[0] = f.jitter[0];
        g.jitter[1] = f.jitter[1];
        g.sharpness = f.sharpness;
        g.sharpen = f.sharpen && f.sharpness > 0.0f;
        g.reset = f.reset;
        g.auto_exposure = f.auto_exposure;
        if (!fsr411->Record(g)) {
            // Missing assets are permanent for this session; the menu shows the reason.
            Fail("FSR 4.1.1: " + fsr411->Error(), fsr411->Error().starts_with("missing"));
            return false;
        }
        fsr411_ticks.push_back(scheduler.CurrentTick());
        if (const std::string d = fsr411->Describe(); d != fsr411_described) {
            fsr411_described = d;
            std::printf("Upscaler: FSR 4.1.1 replay, %s\n", d.c_str());
        }
        problem.clear();
        return true;
    }

    bool RecordLite(const Frame& f) {
        if (fatal) {
            return false;
        }
        if (!instance.IsFsr4Int8Supported()) {
            Fail("FSR 4.1.2 Lite lacks INT8 dot product / compute derivative support", true);
            return false;
        }
        const int preset = std::clamp(f.preset, 0, 4);
        const bool want_sharpen = f.sharpen && f.sharpness > 0.0f;
        const bool want_ae = f.auto_exposure;
        if (!lite_ctx || preset != lite_preset || f.output.width != lite_out_w ||
            f.output.height != lite_out_h || want_sharpen != lite_sharpen ||
            want_ae != lite_auto_exposure) {
            DestroyLite(true);
            lite_dir = LiteAssetDir();
            UsVkAssetLoader loader{};
            loader.userData = &lite_dir;
            loader.readBinary = &LiteReadBinary;
            loader.freeBinary = &LiteFreeBinary;
            loader.fileExists = &LiteFileExists;

            UsVkFsr4CreateInfo ci{};
            ci.physicalDevice = instance.GetPhysicalDevice();
            ci.device = instance.GetDevice();
            ci.variant = USVK_FSR4_VARIANT_412_LITE;
            ci.quality = LiteQualityPreset(preset);
            ci.maxRenderSize = {(f.output.width + 7u) & ~7u, (f.output.height + 7u) & ~7u};
            ci.maxOutputSize = {(f.output.width + 7u) & ~7u, (f.output.height + 7u) & ~7u};
            ci.hdrInput = true;
            ci.depthInverted = false;
            ci.depthInfinite = false;
            ci.autoExposure = want_ae;
            ci.enableSharpening = want_sharpen;
            ci.assetLoader = &loader;

            const UsVkResult cr = usvkFsr4Create(&ci, &lite_ctx);
            if (cr != USVK_OK || !lite_ctx) {
                lite_ctx = nullptr;
                const bool perm = (cr == USVK_ERROR_MISSING_ASSETS ||
                                   cr == USVK_ERROR_INCOMPATIBLE_DEVICE ||
                                   cr == USVK_ERROR_UNSUPPORTED);
                Fail("FSR 4.1.2 Lite create failed (" + std::to_string(int(cr)) + ": " +
                         std::string(usvkResultToString(cr)) + ", dir=" + lite_dir + ")",
                     perm);
                return false;
            }
            lite_preset = preset;
            lite_out_w = f.output.width;
            lite_out_h = f.output.height;
            lite_sharpen = want_sharpen;
            lite_auto_exposure = want_ae;
            std::printf("Upscaler: FSR 4.1.2 Lite INT8 %s model, output %ux%u (dir=%s)\n",
                        usvkFsr4GetModelPresetName(LiteQualityPreset(preset)),
                        f.output.width, f.output.height, lite_dir.c_str());
        }
        RetireLite();
        while (lite_in_flight.size() >= 3) {
            scheduler.Wait(lite_in_flight.front().second);
            RetireLite();
        }
        const u64 frame_id = next_frame_id++;
        const auto make_img = [](const Image& img, VkFormat vk_fmt, UsVkSurfaceFormat fmt) {
            UsVkImage out{};
            out.image = img.image;
            out.view = img.view;
            out.vkFormat = vk_fmt;
            out.format = fmt;
            out.extent = {img.width, img.height};
            out.mipLevels = 1;
            out.layout = USVK_IMAGE_LAYOUT_GENERAL;
            return out;
        };
        UsVkFsr4DispatchDesc d{};
        d.commandBuffer = f.cmdbuf;
        d.color = make_img(f.color, VK_FORMAT_R16G16B16A16_SFLOAT, USVK_FORMAT_R16G16B16A16_FLOAT);
        d.depth = make_img(f.depth, VK_FORMAT_R32_SFLOAT, USVK_FORMAT_R32_FLOAT);
        d.motionVectors = make_img(f.motion, VK_FORMAT_R16G16_SFLOAT, USVK_FORMAT_R16G16_FLOAT);
        d.output = make_img(f.output, VK_FORMAT_R16G16B16A16_SFLOAT, USVK_FORMAT_R16G16B16A16_FLOAT);
        d.renderSize = {f.render_width, f.render_height};
        d.outputSize = {f.output.width, f.output.height};
        d.jitterOffset = {f.jitter[0], f.jitter[1]};
        d.motionVectorScale = {1.0f, 1.0f};
        d.cameraNear = f.near_plane;
        d.cameraFar = f.far_plane;
        d.cameraFovVerticalRadians = f.vertical_fov;
        d.viewSpaceToMeters = 1.0f;
        d.frameTimeMilliseconds = f.frame_ms;
        d.preExposure = 1.0f;
        d.sharpness = f.sharpness;
        d.reset = f.reset;
        d.frameIndex = frame_id;

        const UsVkResult dr = usvkFsr4Dispatch(lite_ctx, &d);
        if (dr != USVK_OK) {
            Fail("FSR 4.1.2 Lite dispatch failed (" + std::to_string(int(dr)) + ": " +
                     std::string(usvkResultToString(dr)) + ")",
                 false);
            lite_in_flight.emplace_back(frame_id, scheduler.CurrentTick());
            return false;
        }
        lite_in_flight.emplace_back(frame_id, scheduler.CurrentTick());
        problem.clear();
        return true;
    }

    bool Record(const Frame& f) {
        if (BbSettings::Get().upscaler == BbSettings::UpscalerFsr411) {
            return Record411(f);
        }
        if (BbSettings::Get().upscaler == BbSettings::UpscalerFsr4Lite) {
            return RecordLite(f);
        }
        if (fatal) {
            return false;
        }
        if (!instance.IsFsr4Int8Supported()) {
            Fail("the GPU lacks INT8 dot product / compute derivative support", true);
            return false;
        }
        const int preset = std::clamp(f.preset, 0, 4);
        if (!context_ok || preset != model || f.output.width != out_width ||
            f.output.height != out_height) {
            Destroy(true);
            if (!CreateBackend(preset, f.output.width, f.output.height)) {
                Destroy(true);
                return false;
            }
        }
        Retire();
        const u64 frame_id = next_frame_id++;
        VkResult begin = ffxFsr4VkBeginFrame(&backend, frame_id);
        while (begin == VK_NOT_READY && !in_flight.empty()) {
            scheduler.Wait(in_flight.front().second);
            Retire();
            begin = ffxFsr4VkBeginFrame(&backend, frame_id);
        }
        if (begin != VK_SUCCESS) {
            Fail("no free provider frame (" + std::to_string(int(begin)) + ")", false);
            return false;
        }
        // bbport: a frame begun here must reach RetireFrame even when it records nothing,
        // or every later BeginFrame fails (VK_ERROR_VALIDATION_FAILED_EXT).
        const auto abandon = [&] { in_flight.emplace_back(frame_id, scheduler.CurrentTick()); };
        constexpr VkAccessFlags read = VK_ACCESS_SHADER_READ_BIT;
        const std::array<std::pair<const Image*, VkAccessFlags>, 4> images{{
            {&f.color, read},
            {&f.depth, read},
            {&f.motion, read},
            {&f.output, read | VK_ACCESS_SHADER_WRITE_BIT},
        }};
        static constexpr const char* names[] = {"color", "depth", "motion", "output"};
        for (u32 i = 0; i < images.size(); ++i) {
            if (const VkResult result = Register(*images[i].first, images[i].second);
                result != VK_SUCCESS) {
                Fail(std::string{"external image registration failed ("} + names[i] + ", " +
                         std::to_string(int(result)) + ")",
                     false);
                abandon();
                return false;
            }
        }
        const auto resource = [](const Image& image, u32 format, u32 state) {
            FfxApiResource r{};
            r.resource = reinterpret_cast<void*>(VkImageView(image.view));
            r.description.type = FFX_RESOURCE_TYPE_TEXTURE2D;
            r.description.format = format;
            r.description.width = image.width;
            r.description.height = image.height;
            r.description.depth = 1;
            r.description.mipCount = 1;
            r.state = state;
            return r;
        };
        ffxDispatchDescUpscale d{};
        d.header.type = FFX_API_DISPATCH_DESC_TYPE_UPSCALE;
        d.commandList = reinterpret_cast<void*>(VkCommandBuffer(f.cmdbuf));
        d.color = resource(f.color, FFX_SURFACE_FORMAT_R16G16B16A16_FLOAT,
                           FFX_API_RESOURCE_STATE_COMPUTE_READ);
        d.depth = resource(f.depth, FFX_SURFACE_FORMAT_R32_FLOAT,
                           FFX_API_RESOURCE_STATE_COMPUTE_READ);
        d.motionVectors = resource(f.motion, FFX_SURFACE_FORMAT_R16G16_FLOAT,
                                   FFX_API_RESOURCE_STATE_COMPUTE_READ);
        d.output = resource(f.output, FFX_SURFACE_FORMAT_R16G16B16A16_FLOAT,
                            FFX_API_RESOURCE_STATE_UNORDERED_ACCESS);
        d.jitterOffset = {f.jitter[0], f.jitter[1]};
        // Vectors are in render pixels; the provider divides by the render size.
        d.motionVectorScale = {1.0f, 1.0f};
        d.renderSize = {f.render_width, f.render_height};
        d.upscaleSize = {f.output.width, f.output.height};
        d.enableSharpening = f.sharpen && f.sharpness > 0.0f;
        d.sharpness = f.sharpness;
        d.enableAutoExposure = f.auto_exposure;
        d.frameTimeDelta = f.frame_ms;
        d.preExposure = 1.0f;
        d.reset = f.reset;
        d.cameraNear = f.near_plane;
        d.cameraFar = f.far_plane;
        d.cameraFovAngleVertical = f.vertical_fov;
        d.viewSpaceToMetersFactor = 1.0f;
        if (const auto result = ffxFsr4V07Dispatch(&context, &d.header);
            result != FFX_API_RETURN_OK) {
            Fail("dispatch failed (" + std::to_string(result) + ")", false);
            abandon();
            return false;
        }
        in_flight.emplace_back(frame_id, scheduler.CurrentTick());
        problem.clear();
        return true;
    }
};

Fsr4Upscaler::Fsr4Upscaler(const Instance& instance, Scheduler& scheduler)
    : impl{std::make_unique<Impl>(instance, scheduler)} {}

Fsr4Upscaler::~Fsr4Upscaler() = default;

bool Fsr4Upscaler::Record(const Frame& frame) {
    return impl->Record(frame);
}

const char* Fsr4Upscaler::Problem() const noexcept {
    return impl->problem.empty() ? nullptr : impl->problem.c_str();
}

bool Fsr4Upscaler::Fatal() const noexcept {
    return impl->fatal;
}

} // namespace Vulkan
