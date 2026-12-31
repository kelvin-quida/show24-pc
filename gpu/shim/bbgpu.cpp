#include "bbport_write_log.h"
// bbport: glue between the C loader and the vendored shadPS4 video core.
#include "bbport_overlay.h"
#include "bbport_prof_export.h"
#include "bbport_settings.h"
#include "bbport_copy.h"
#ifndef _WIN32
#include <sys/resource.h>
#endif
#include "bbport_toggles.h"
#include <algorithm>
#include <array>
#include <cstdio>
#include <cstdlib>
#include <atomic>
#include <condition_variable>
#include <boost/asio/io_context.hpp>
#include "common/polyfill_thread.h"
#include "video_core/renderdoc.h"
#include <cstring>
#include <mutex>
#include <string>
#include <chrono>
#include <thread>
#include <vector>
#include <SDL3/SDL.h>
#include "../bbgpu.h"
#include "core/show23_gfx.h"
#include "common/elf_info.h"
#include "common/logging/log.h"
#include "common/rdtsc.h"
#include "core/libraries/kernel/orbis_error.h"
#include "core/libraries/libs.h"
#include "core/memory.h"
#include "core/signals.h"
#include "sdl_window.h"
#include "video_core/renderer_vulkan/vk_rasterizer.h"
#include "video_core/texture_cache/button_prompts.h"

extern "C" {
// runtime_memory.c
int runtime_memory_is_mapped(uintptr_t address, uint64_t size);
int runtime_memory_write_backing(uintptr_t address, const void* data, uint64_t size);
uint64_t runtime_memory_clamp(uintptr_t address, uint64_t size);
int runtime_memory_region(uintptr_t address, uintptr_t* start, uintptr_t* end, int* mapped);
void runtime_memory_gpu_protect(uintptr_t address, uint64_t size, int read, int write);
typedef void (*RuntimeGpuRange)(uintptr_t address, uint64_t size);
// runtime_kernel.c: one clock for guest and GPU timestamps
uint64_t runtime_process_time_us(void);
uint64_t runtime_process_time_counter(void);
uint64_t runtime_tsc_frequency(void);
int32_t* runtime_errno(void);
void runtime_memory_set_gpu_hooks(RuntimeGpuRange map, RuntimeGpuRange unmap, RuntimeGpuRange invalidate);
}

Frontend::WindowSDL* g_window = nullptr;

namespace Libraries::GnmDriver { void RegisterLib(Core::Loader::SymbolsResolver* sym); }
#ifndef BBGPU_GPU_ONLY
namespace Libraries::AvPlayer { void RegisterLib(Core::Loader::SymbolsResolver* sym); }
namespace Libraries::Videodec2 { void RegisterLib(Core::Loader::SymbolsResolver* sym); }
#endif
namespace Libraries::VideoOut { void RegisterLib(Core::Loader::SymbolsResolver* sym); }
namespace Libraries::Kernel { void RegisterEventQueue(Core::Loader::SymbolsResolver* sym); }

namespace {
struct Symbol {
    std::string nid, library, module;
    u64 address;
};
std::vector<Symbol> g_symbols;
u32 g_sdk_version;
} // namespace

#if defined(BBGPU_BUILD_DLL) && defined(_WIN32)
#define BBGPU_API extern "C" __declspec(dllexport)
#else
#define BBGPU_API extern "C"
#endif

#ifdef BBGPU_BUILD_DLL
namespace BbGpuBridgeInternal {
bool GetSymbolAt(unsigned index, const char** out_nid, const char** out_lib,
                 const char** out_mod, uintptr_t* out_addr) {
    if (index >= g_symbols.size()) return false;
    const auto& s = g_symbols[index];
    if (out_nid) *out_nid = s.nid.c_str();
    if (out_lib) *out_lib = s.library.c_str();
    if (out_mod) *out_mod = s.module.c_str();
    if (out_addr) *out_addr = static_cast<uintptr_t>(s.address);
    return true;
}
bool TryRecoverSpeculativeFault(void* ucontext);
void InvokeWindowClose();
} // namespace BbGpuBridgeInternal
#endif

namespace Core::Loader {
void SymbolsResolver::AddSymbol(const char* nid, const char* library, const char* module, SymbolType,
                                u64 address) {
    g_symbols.push_back({nid, library, module, address});
}
} // namespace Core::Loader

// ElfInfo's fields are private to Core::Emulator; the port fills them here.
namespace Core {
class Emulator {
public:
    static void FillElfInfo(const BbGpuConfig& config) {
        auto& info = Common::ElfInfo::Instance();
        info.initialized = true;
        info.game_serial = config.serial ? config.serial : "UNKNOWN";
        info.title = config.title ? config.title : "";
        info.sdk_ver = config.sdk_version;
        info.psf_attributes.raw = config.psf_attributes;
    }
};

static std::atomic<u64> g_gpu_map_gen{0};

void MemoryManager::SetRasterizer(Vulkan::Rasterizer* rasterizer_) {
    rasterizer = rasterizer_;
    // Existing guest mappings are replayed by the runtime when hooks are installed.
    runtime_memory_set_gpu_hooks(
        [](uintptr_t address, uint64_t size) {
            auto* r = Memory::Instance()->GetRasterizer();
            r->RegisterMemory(address, size);
            r->MapMemory(address, size);
            g_gpu_map_gen.fetch_add(1, std::memory_order_release);
        },
        [](uintptr_t address, uint64_t size) {
            Memory::Instance()->GetRasterizer()->UnmapMemory(address, size);
            g_gpu_map_gen.fetch_add(1, std::memory_order_release);
        },
        [](uintptr_t address, uint64_t size) {
            Memory::Instance()->GetRasterizer()->InvalidateMemory(address, size);
        });
    g_gpu_map_gen.fetch_add(1, std::memory_order_release);
}
void MemoryManager::InvalidateMemory(VAddr address, u64 size) {
    if (rasterizer) rasterizer->InvalidateMemory(address, size);
}
namespace {
struct BbTlsClampEntry {
    u64 gen = 0;
    VAddr start = 0;
    VAddr end = 0;
};
struct BbTlsRegionEntry {
    u64 gen = 0;
    VAddr start = 0;
    VAddr end = 0;
    int mapped = 0;
};
thread_local BbTlsClampEntry tl_clamp[8]{};
thread_local u32 tl_clamp_next = 0;
thread_local BbTlsRegionEntry tl_region[8]{};
thread_local u32 tl_region_next = 0;
} // namespace
u64 MemoryManager::ClampRangeSize(VAddr virtual_addr, u64 size) {
    if (size == 0) {
        return 0;
    }
    const u64 gen = g_gpu_map_gen.load(std::memory_order_acquire);
    if (gen != 0) {
        for (const auto& e : tl_clamp) {
            if (e.gen == gen && virtual_addr >= e.start && virtual_addr < e.end) {
                const u64 avail = e.end - virtual_addr;
                return avail < size ? avail : size;
            }
        }
        uintptr_t rstart = 0, rend = 0;
        int mapped = 0;
        if (runtime_memory_region(virtual_addr, &rstart, &rend, &mapped) && mapped) {
            const u64 total_avail = runtime_memory_clamp(rstart, UINT64_MAX);
            if (total_avail > 0 && virtual_addr >= rstart &&
                virtual_addr < rstart + total_avail) {
                auto& dst = tl_clamp[tl_clamp_next++ & 7u];
                dst = {gen, static_cast<VAddr>(rstart), static_cast<VAddr>(rstart + total_avail)};
                const u64 avail = (rstart + total_avail) - virtual_addr;
                return avail < size ? avail : size;
            }
        }
    }
    return runtime_memory_clamp(virtual_addr, size);
}
static void CopySparseSerial(VAddr source, u8* dest, u64 size) {
    const u64 gen = g_gpu_map_gen.load(std::memory_order_acquire);
    while (size) {
        uintptr_t start = 0, end = 0;
        int mapped = 0;
        bool hit = false;
        if (gen != 0) {
            for (const auto& e : tl_region) {
                if (e.gen == gen && source >= e.start && source < e.end) {
                    end = e.end;
                    mapped = e.mapped;
                    hit = true;
                    break;
                }
            }
        }
        if (!hit) {
            if (!runtime_memory_region(source, &start, &end, &mapped)) {
                end = source + size;
                mapped = 0;
            } else if (gen != 0 && end > start) {
                auto& dst = tl_region[tl_region_next++ & 7u];
                dst = {gen, static_cast<VAddr>(start), static_cast<VAddr>(end), mapped};
            }
        }
        const u64 n = std::min<u64>(size, end - source);
        if (mapped) std::memcpy(dest, reinterpret_cast<const void*>(source), n);
        else std::memset(dest, 0, n);
        source += n; dest += n; size -= n;
    }
}
void MemoryManager::CopySparseMemory(VAddr source, u8* dest, u64 size) {
    // bbport: large uploads (streaming) are split across the copy threads.
    constexpr u64 Chunk = 512 * 1024;
    if (size < 4 * Chunk || !BbCopy::Enabled()) {
        return CopySparseSerial(source, dest, size);
    }
    BbCopy::ParallelFor((size + Chunk - 1) / Chunk, [&](std::size_t i) {
        const u64 offset = i * Chunk;
        CopySparseSerial(source + offset, dest + offset, std::min(Chunk, size - offset));
    });
}
bool MemoryManager::TryWriteBacking(void* address, const void* data, u64 size) {
    BbWriteLog::Note(reinterpret_cast<uintptr_t>(address), data, size, BbWriteLog::Backing);
    return runtime_memory_write_backing(reinterpret_cast<uintptr_t>(address), data, size) != 0;
}
void AddressSpace::Protect(VAddr virtual_addr, u64 size, MemoryPermission perms) {
    BbStats::Timer timer{BbStats::t_protect};
    const u64 pages = (size + 4095) / 4096;
    BbStats::protect_calls.fetch_add(1, std::memory_order_relaxed);
    BbStats::protect_pages.fetch_add(pages, std::memory_order_relaxed);
    if (!True(perms & MemoryPermission::Write)) {
        BbStats::protect_revoke_calls.fetch_add(1, std::memory_order_relaxed);
        BbStats::protect_revoke_pages.fetch_add(pages, std::memory_order_relaxed);
    }
    runtime_memory_gpu_protect(virtual_addr, size, True(perms & MemoryPermission::Read),
                               True(perms & MemoryPermission::Write));
}
boost::icl::interval_set<VAddr> AddressSpace::GetUsableRegions() {
    boost::icl::interval_set<VAddr> set;
    set += boost::icl::interval<VAddr>::right_open(0x10'0000'0000ULL, 0xfc'0000'0000ULL);
    return set;
}
} // namespace Core

// Kernel services the vendored libraries call directly.
namespace Libraries::Kernel {
u64 PS4_SYSV_ABI sceKernelGetTscFrequency() { return runtime_tsc_frequency(); }
u64 PS4_SYSV_ABI sceKernelReadTsc() { return Common::FencedRDTSC(); }
u64 PS4_SYSV_ABI sceKernelGetProcessTime() { return runtime_process_time_us(); }
u64 PS4_SYSV_ABI sceKernelGetProcessTimeCounter() { return runtime_process_time_counter(); }
u64 PS4_SYSV_ABI sceKernelGetProcessTimeCounterFrequency() { return 1'000'000'000; }
s32 PS4_SYSV_ABI sceKernelIsNeoMode() {
    return BbSettings::Get().startup_neo_mode ? 1 : 0;
}
s32 PS4_SYSV_ABI sceKernelGetCompiledSdkVersion(s32* ver) {
    if (!ver) return ORBIS_KERNEL_ERROR_EINVAL;
    *ver = s32(g_sdk_version);
    return ORBIS_OK;
}
s32 PS4_SYSV_ABI sceKernelUsleep(u32 microseconds) {
    std::this_thread::sleep_for(std::chrono::microseconds(microseconds));
    return ORBIS_OK;
}
} // namespace Libraries::Kernel

namespace {
// SDL video must be driven from one thread: the window lives on its own host thread.
std::thread g_window_thread;
std::mutex g_window_mutex;
std::condition_variable g_window_cv;
bool g_window_ready;
} // namespace

u32 BbDisplayRefreshHz() {
    static const u32 hz = [] {
        const SDL_DisplayMode* mode = SDL_GetCurrentDisplayMode(SDL_GetPrimaryDisplay());
        const u32 rate = mode && mode->refresh_rate > 0 ? u32(mode->refresh_rate + 0.5f) : 60;
        std::printf("GPU: vblank follows the display refresh rate, %u Hz\n", rate);
        return std::max<u32>(rate, 60);
    }();
    return hz;
}

#ifdef BB_PGO_GENERATE
#if defined(__clang__)
#include "bb_pgo_dir.h"
extern "C" int __llvm_profile_write_file(void);
extern "C" void __llvm_profile_set_filename(const char* name);

static std::mutex g_pgo_write_mutex;
static std::string g_pgo_file_pattern;

static void ConfigureLlvmProfileFile() {
    if (!std::getenv("LLVM_PROFILE_FILE")) {
        g_pgo_file_pattern = std::string(BB_PGO_DIR_PATH) + "/bbgpu_%p_%m.profraw";
        __llvm_profile_set_filename(g_pgo_file_pattern.c_str());
    }
}

static void FlushPgoProfile(const char* reason) {
    std::scoped_lock lock{g_pgo_write_mutex};
    // Keep cumulative counters in memory: LLVM overwrites the .profraw file rather than merging.
    const int rc = __llvm_profile_write_file();
    std::printf("PGO: profile written (%s, rc=%d)\n", reason, rc);
    std::fflush(stdout);
}
#else
extern "C" void __gcov_dump(void);
extern "C" void __gcov_reset(void);

static void ConfigureLlvmProfileFile() {}

static void FlushPgoProfile(const char* reason) {
    __gcov_dump();
    __gcov_reset();
    std::printf("PGO: profile written (%s)\n", reason);
    std::fflush(stdout);
}
#endif
// Instrumented build (BB_PGO=generate): the game often ends through _exit (watchdog, guest
// exit), which skips the profile write at exit. Flush periodically every 30 s and on window close.
static void StartProfileWriter() {
    ConfigureLlvmProfileFile();
    std::thread([] {
        Common::SetCurrentThreadName("bb:pgo");
        for (;;) {
            std::this_thread::sleep_for(std::chrono::seconds(30));
            FlushPgoProfile("periodic");
        }
    }).detach();
}
#endif

BBGPU_API int bbgpu_init(const BbGpuConfig* config) {
    BbSettings::Load();
    const bool neo_mode = BbSettings::Get().startup_neo_mode;
#ifdef _WIN32
    _putenv_s("BB_NEO_MODE", neo_mode ? "1" : "0");
    if (neo_mode) {
        if (!std::getenv("BB_INTERNAL_WIDTH")) _putenv_s("BB_INTERNAL_WIDTH", "3840");
        if (!std::getenv("BB_INTERNAL_HEIGHT")) _putenv_s("BB_INTERNAL_HEIGHT", "2160");
    }
#else
    setenv("BB_NEO_MODE", neo_mode ? "1" : "0", 1);
    if (neo_mode) {
        if (!std::getenv("BB_INTERNAL_WIDTH")) setenv("BB_INTERNAL_WIDTH", "3840", 0);
        if (!std::getenv("BB_INTERNAL_HEIGHT")) setenv("BB_INTERNAL_HEIGHT", "2160", 0);
    }
#endif
    if (neo_mode) {
        std::printf("PS4 Pro (Neo) mode: ON (VideoOut 3840x2160)\n");
        std::fflush(stdout);
    }
    // show23-gfx: the Show 23 graphics fixes follow the title id (before the device exists).
    Show23Gfx::Configure(config->serial);
#ifdef BB_PGO_GENERATE
    StartProfileWriter();
#endif
    g_sdk_version = config->sdk_version;
#ifdef _WIN32
    if (config->user_dir && !std::getenv("BB_GPU_USER_DIR")) _putenv_s("BB_GPU_USER_DIR", config->user_dir);
#else
    if (config->user_dir) setenv("BB_GPU_USER_DIR", config->user_dir, 0);
#endif
    Core::Emulator::FillElfInfo(*config);
    const std::string title = config->title ? config->title : "Bloodborne";
    s32 width = config->width, height = config->height;
    // bbport: BB_WINDOW_SIZE=WxH overrides the window's size; otherwise follow saved output_res.
    if (const char* size = std::getenv("BB_WINDOW_SIZE")) {
        int w = 0, h = 0;
        if (std::sscanf(size, "%dx%d", &w, &h) == 2 && w >= 640 && h >= 360 && w <= 7680 && h <= 4320) {
            width = w;
            height = h;
        }
    } else {
        const int out_idx = std::clamp(BbSettings::Get().output_res.load(), 0,
                                       BbSettings::OutputCount - 1);
        width = BbSettings::OutputWidths[out_idx];
        height = BbSettings::OutputHeights[out_idx];
    }
    g_window_thread = std::thread([title, width, height] {
        Common::SetCurrentThreadName("bb:window");
        auto* window = new Frontend::WindowSDL(width, height, title.c_str());
        {
            std::scoped_lock lock{g_window_mutex};
            g_window = window;
            g_window_ready = true;
        }
        g_window_cv.notify_all();
        while (window->PollEvents()) {
            SDL_Delay(2);
        }
        std::printf("Window closed (close button, Alt+F4 or system quit request)\n");
        std::fflush(stdout);
        Vulkan::FlushPipelineCacheForExit();
#ifdef BB_PGO_GENERATE
        FlushPgoProfile("window_close");
#endif
#ifdef BBGPU_BUILD_DLL
        BbGpuBridgeInternal::InvokeWindowClose();
#else
        std::_Exit(0);
#endif
    });
    g_window_thread.detach();
    {
        std::unique_lock lock{g_window_mutex};
        g_window_cv.wait(lock, [] { return g_window_ready; });
    }
    Core::Loader::SymbolsResolver resolver;
    // GnmDriver creates the presenter that the VideoOut present thread uses.
    Libraries::GnmDriver::RegisterLib(&resolver);
    Libraries::VideoOut::RegisterLib(&resolver);
    return 0;
}

namespace Libraries::Kernel { void StartKernelService(); }
#ifndef BBGPU_GPU_ONLY
extern "C" void bbnet_register(void); // bbnet/bbnet_glue.cpp: network and PSN (co-op)
#endif
BBGPU_API void bbgpu_register_kernel(void) {
    Libraries::Kernel::StartKernelService();
    Core::Loader::SymbolsResolver resolver;
    Libraries::Kernel::RegisterEventQueue(&resolver);
#ifndef BBGPU_GPU_ONLY
    Libraries::AvPlayer::RegisterLib(&resolver);
    Libraries::Videodec2::RegisterLib(&resolver);
    bbnet_register();
#endif
}

BBGPU_API uintptr_t bbgpu_resolve(const char* scoped_nid) {
    const char* hash = std::strchr(scoped_nid, '#');
    const size_t length = hash ? size_t(hash - scoped_nid) : std::strlen(scoped_nid);
    for (const auto& symbol : g_symbols) {
        if (symbol.nid.size() == length && !std::memcmp(symbol.nid.data(), scoped_nid, length)) {
            return uintptr_t(symbol.address);
        }
    }
    return 0;
}

BBGPU_API int bbgpu_handle_fault(void* ucontext, void* address) {
    // bbport diagnosis: BB_FAULT_TIMES=1 — how long handled faults stop the faulting thread,
    // as a histogram every 5 s.
    static const bool fault_times = [] {
        const char* env = std::getenv("BB_FAULT_TIMES");
        return env && env[0] == '1';
    }();
    if (!fault_times) {
        if (Core::Signals::Instance()->DispatchAccessViolation(ucontext, address)) {
            return 1;
        }
#ifdef BBGPU_BUILD_DLL
        if (BbGpuBridgeInternal::TryRecoverSpeculativeFault(ucontext)) {
            return 1;
        }
#endif
        return 0;
    }
    const auto start = std::chrono::steady_clock::now();
    const bool handled = Core::Signals::Instance()->DispatchAccessViolation(ucontext, address);
    const auto us = std::chrono::duration_cast<std::chrono::microseconds>(
                        std::chrono::steady_clock::now() - start)
                        .count();
    static std::array<std::atomic<u32>, 6> buckets{};
    static std::atomic<s64> longest{0};
    static std::atomic<s64> window{start.time_since_epoch().count()};
    if (handled) {
        const u32 b = us < 10 ? 0 : us < 100 ? 1 : us < 1000 ? 2 : us < 5000 ? 3 : us < 20000 ? 4 : 5;
        buckets[b].fetch_add(1, std::memory_order_relaxed);
        BbProf::RecordFaultBucket(b, static_cast<uint64_t>(us > 0 ? us : 0));
        static std::atomic<u32> slow_reports{0};
        if (us >= 1000 && slow_reports.fetch_add(1, std::memory_order_relaxed) < 300) {
            std::printf("Slow fault: %lld us at %p\n", static_cast<long long>(us), address);
        }
        s64 seen = longest.load(std::memory_order_relaxed);
        while (us > seen && !longest.compare_exchange_weak(seen, us)) {
        }
    }
    const s64 now = std::chrono::steady_clock::now().time_since_epoch().count();
    s64 last = window.load(std::memory_order_relaxed);
    if (now - last >= 5'000'000'000 && window.compare_exchange_strong(last, now)) {
        std::printf("Fault times: <10 us %u, <100 us %u, <1 ms %u, <5 ms %u, <20 ms %u, 20+ ms %u; "
                    "longest %lld us\n",
                    buckets[0].exchange(0), buckets[1].exchange(0), buckets[2].exchange(0),
                    buckets[3].exchange(0), buckets[4].exchange(0), buckets[5].exchange(0),
                    static_cast<long long>(longest.exchange(0)));
    }
    return handled ? 1 : 0;
}

BBGPU_API unsigned bbgpu_symbol_count(void) {
    return unsigned(g_symbols.size());
}

// Kernel service thread: runs boost::asio timers for equeue timer events.
namespace Libraries::Kernel {
boost::asio::io_context io_context;
static std::mutex m_asio_req;
static std::condition_variable_any cv_asio_req;
static std::atomic<u32> asio_requests;
static std::jthread service_thread;

void KernelSignalRequest() {
    std::unique_lock lock{m_asio_req};
    ++asio_requests;
    cv_asio_req.notify_one();
}

static void KernelServiceThread(std::stop_token stoken) {
    Common::SetCurrentThreadName("bb:kernel_service");
    while (!stoken.stop_requested()) {
        {
            std::unique_lock lock{m_asio_req};
            cv_asio_req.wait(lock, stoken, [] { return asio_requests != 0; });
        }
        if (stoken.stop_requested()) break;
        io_context.run();
        io_context.restart();
        asio_requests = 0;
    }
}

void StartKernelService() {
    service_thread = std::jthread{KernelServiceThread};
}

int* PS4_SYSV_ABI __Error() {
    return runtime_errno();
}
} // namespace Libraries::Kernel

// RenderDoc capture hooks: not used by the port.
namespace VideoCore {
void LoadRenderDoc() {}
void StartCapture() {}
void EndCapture() {}
void TriggerCapture() {}
void SetOutputDir(const std::filesystem::path&, const std::string&) {}
bool IsRenderDocLoaded() { return false; }
void RequestScreenshot(ScreenshotRequest) {}
u32 ConsumeGameOnlyScreenshotRequests() { return 0; }
u32 ConsumeWithOverlaysScreenshotRequests() { return 0; }
ScreenshotRequests ConsumeScreenshotRequests() { return {}; }
} // namespace VideoCore

BBGPU_API void bbgpu_prompts_controller(int device) {
    VideoCore::ButtonPrompts::SetDevice(device);
}

BBGPU_API void bbgpu_trophy_notify(int grade, const char* game, const char* name, const void* png,
                                    uint64_t png_size) {
    const auto* bytes = static_cast<const unsigned char*>(png);
    BbOverlay::NotifyTrophy(grade, game ? game : "", name ? name : "",
                            bytes && png_size ? std::vector<unsigned char>(bytes, bytes + png_size)
                                              : std::vector<unsigned char>());
}

BBGPU_API int bbgpu_overlay_captures_input(void) {
    return BbOverlay::CapturesInput() ? 1 : 0;
}

BBGPU_API int bbgpu_text_input_begin(const char* initial, const char* prompt) {
    if (!g_window) return 0;
    g_window->BeginTextInput(initial ? initial : "", prompt ? prompt : "Text");
    return 1;
}

BBGPU_API int bbgpu_text_input_poll(char* out, uint64_t size) {
    if (!g_window) return 2;
    std::string text;
    const int state = g_window->PollTextInput(text);
    if (size) {
        const size_t n = std::min<size_t>(text.size(), size - 1);
        std::memcpy(out, text.data(), n);
        out[n] = 0;
    }
    return state;
}
