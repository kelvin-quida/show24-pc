// SPDX-License-Identifier: GPL-2.0-or-later
#include "bbport_prof_export.h"
#include "bbport_toggles.h"

#include <algorithm>
#include <array>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <filesystem>
#include <mutex>
#include <string>
#include <unordered_map>
#include <vector>
#ifdef _WIN32
#ifndef WIN32_LEAN_AND_MEAN
#define WIN32_LEAN_AND_MEAN
#endif
#ifndef NOMINMAX
#define NOMINMAX
#endif
#include <windows.h>
#else
#include <pthread.h>
#endif

namespace BbProf {
namespace {

Counters g_counters;
std::mutex g_mutex;

std::vector<ShaderProfRecord> g_shaders;
constexpr size_t MaxShaderRecords = 4096;

std::vector<double> g_frame_ms;
constexpr size_t MaxFrameSamples = 16384;
uint64_t g_total_frames = 0;
uint64_t g_stutters_33ms = 0;
uint64_t g_stutters_50ms = 0;

std::array<std::atomic<uint64_t>, 6> g_fault_buckets{};
std::atomic<uint64_t> g_fault_longest_us{0};

struct WaitEntry {
    uint64_t count = 0;
    uint64_t total_ns = 0;
    uint64_t max_ns = 0;
};
std::unordered_map<std::string, WaitEntry> g_waits;

JsonProviderFn g_gpu_passes_provider;
JsonProviderFn g_draw_pipe_provider;
JsonProviderFn g_draw_phases_provider;
JsonProviderFn g_vram_provider;
CriticalPathProviderFn g_critical_path_provider;

std::vector<PipelineHwRecord> g_pipeline_hw;
constexpr size_t MaxPipelineHwRecords = 256;

std::array<LockStat, 32> g_locks{};
std::atomic<size_t> g_lock_count{0};

struct BarrierShaderSlot {
    std::atomic<uint64_t> hash{0};
    std::atomic<uint8_t> is_compute{0};
    std::atomic<uint64_t> flushes{0};
    std::atomic<uint64_t> raw{0};
    std::atomic<uint64_t> waw{0};
    std::atomic<uint64_t> war{0};
    std::atomic<uint64_t> img{0};
};
constexpr size_t MaxBarrierShaderSlots = 512;
std::array<BarrierShaderSlot, MaxBarrierShaderSlots> g_barrier_shaders{};

struct AllocCounters {
    std::atomic<uint64_t> img_allocs{0}, img_frees{0}, img_alloc_bytes{0}, img_free_bytes{0};
    std::atomic<uint64_t> img_live_bytes{0}, img_peak_bytes{0};
    std::atomic<uint64_t> buf_allocs{0}, buf_frees{0}, buf_alloc_bytes{0}, buf_free_bytes{0};
    std::atomic<uint64_t> buf_live_bytes{0}, buf_peak_bytes{0};
    std::atomic<uint64_t> staging_requests{0}, staging_bytes{0};
    std::array<std::atomic<uint64_t>, 5> buckets{}; /* <=4K, <=64K, <=1M, <=16M, >16M */
} g_allocs;

struct TopImageAlloc {
    uint64_t vram_bytes = 0;
    uint64_t guest_bytes = 0;
    uint32_t w = 0, h = 0, fmt = 0;
};
std::vector<TopImageAlloc> g_top_images;

// Per-frame critical path state (guarded by g_mutex).
struct FrameCritSample {
    uint64_t frame_idx = 0;
    double frame_ms = 0.0;
    double stage_a_drain_ms = 0.0;
    double stage_b_busy_ms = 0.0;
    double stage_b_bind_tex_ms = 0.0;
    double stage_b_bind_buf_ms = 0.0;
    double gpu_active_ms = 0.0;
    double gpu_idle_ms = 0.0;
    double vk_wait_ms = 0.0;
    double host_copy_wait_ms = 0.0;
    double fault_wait_ms = 0.0;
    double shader_compile_ms = 0.0;
    double other_ms = 0.0;
    uint64_t draws = 0;
    uint64_t evictions = 0;
    const char* dominant = "guest_or_present";
};
constexpr size_t NumCritStages = 8;
const char* const kCritStageNames[NumCritStages] = {
    "stage_b_record", "stage_a_drain", "gpu_exec", "vk_wait",
    "host_copy_wait", "fault_wait", "shader_compile", "guest_or_present",
};
struct CritPrevState {
    bool valid = false;
    CriticalPathSnapshot snap{};
    uint64_t draws = 0;
    uint64_t evictions = 0;
    uint64_t vk_wait_ns = 0;
    uint64_t host_copy_wait_ns = 0;
    uint64_t fault_wait_ns = 0;
    uint64_t shader_compile_ns = 0;
} g_crit_prev;
std::array<uint64_t, NumCritStages> g_crit_hits{};
std::array<double, NumCritStages> g_crit_sum_ms{};
uint64_t g_crit_frames = 0;
std::vector<FrameCritSample> g_slowest_frames;
constexpr size_t MaxSlowestFrames = 25;

std::atomic<bool> g_flushing{false};
std::chrono::steady_clock::time_point g_start_time = std::chrono::steady_clock::now();
std::chrono::steady_clock::time_point g_last_flush_time = std::chrono::steady_clock::now();

void WriteEscaped(FILE* fp, const std::string& s) {
    std::fputc('"', fp);
    for (unsigned char c : s) {
        if (c == '"' || c == '\\') {
            std::fputc('\\', fp);
            std::fputc(c, fp);
        } else if (c == '\n') {
            std::fputs("\\n", fp);
        } else if (c == '\r') {
            std::fputs("\\r", fp);
        } else if (c == '\t') {
            std::fputs("\\t", fp);
        } else if (c < 0x20) {
            std::fprintf(fp, "\\u%04x", unsigned(c));
        } else {
            std::fputc(c, fp);
        }
    }
    std::fputc('"', fp);
}

const char* HwStageName(uint32_t s) {
    // Matches Shader::HwStage in shader_recompiler/runtime_info.h
    switch (s) {
    case 0: return "Fragment";
    case 1: return "Vertex";
    case 2: return "Geometry";
    case 3: return "Export";
    case 4: return "Hull";
    case 5: return "Local";
    case 6: return "Compute";
    default: return "Unknown";
    }
}

void UpdateAtomicPeak(std::atomic<uint64_t>& peak, uint64_t value) noexcept {
    uint64_t cur = peak.load(std::memory_order_relaxed);
    while (value > cur && !peak.compare_exchange_weak(cur, value, std::memory_order_relaxed)) {
    }
}

} // namespace

uint32_t CurrentTid() noexcept {
#ifdef _WIN32
    return static_cast<uint32_t>(GetCurrentThreadId());
#else
    return static_cast<uint32_t>(reinterpret_cast<uintptr_t>(pthread_self()));
#endif
}

uint64_t SteadyNowNs() noexcept {
    return static_cast<uint64_t>(
        std::chrono::duration_cast<std::chrono::nanoseconds>(
            std::chrono::steady_clock::now().time_since_epoch())
            .count());
}

LockStat* RegisterLock(const char* name) {
    std::scoped_lock lk{g_mutex};
    const size_t n = g_lock_count.load(std::memory_order_relaxed);
    for (size_t i = 0; i < n; ++i) {
        if (g_locks[i].name && name && std::strcmp(g_locks[i].name, name) == 0) {
            return &g_locks[i];
        }
    }
    if (n >= g_locks.size()) {
        return nullptr;
    }
    g_locks[n].name = name;
    g_lock_count.store(n + 1, std::memory_order_release);
    return &g_locks[n];
}

void RecordPipelineHwStats(const PipelineHwRecord& rec) {
    if (!Enabled()) return;
    std::scoped_lock lk{g_mutex};
    if (g_pipeline_hw.size() < MaxPipelineHwRecords) {
        g_pipeline_hw.push_back(rec);
    }
}

void SetCriticalPathProvider(CriticalPathProviderFn fn) {
    std::scoped_lock lk{g_mutex};
    g_critical_path_provider = std::move(fn);
}

void RecordGpuAlloc(bool is_image, uint64_t vram_bytes, uint64_t guest_bytes,
                    uint32_t w, uint32_t h, uint32_t fmt_u32) {
    if (!Enabled()) return;
    if (vram_bytes <= 4096ULL) g_allocs.buckets[0].fetch_add(1, std::memory_order_relaxed);
    else if (vram_bytes <= 65536ULL) g_allocs.buckets[1].fetch_add(1, std::memory_order_relaxed);
    else if (vram_bytes <= 1048576ULL) g_allocs.buckets[2].fetch_add(1, std::memory_order_relaxed);
    else if (vram_bytes <= 16777216ULL) g_allocs.buckets[3].fetch_add(1, std::memory_order_relaxed);
    else g_allocs.buckets[4].fetch_add(1, std::memory_order_relaxed);

    if (is_image) {
        g_allocs.img_allocs.fetch_add(1, std::memory_order_relaxed);
        g_allocs.img_alloc_bytes.fetch_add(vram_bytes, std::memory_order_relaxed);
        const uint64_t live = g_allocs.img_live_bytes.fetch_add(vram_bytes, std::memory_order_relaxed) + vram_bytes;
        UpdateAtomicPeak(g_allocs.img_peak_bytes, live);
        if (vram_bytes >= (16ULL << 20) || (guest_bytes > 0 && double(vram_bytes) / double(guest_bytes) >= 1.5 && vram_bytes >= (4ULL << 20))) {
            std::scoped_lock lk{g_mutex};
            g_top_images.push_back({vram_bytes, guest_bytes, w, h, fmt_u32});
            if (g_top_images.size() > 64) {
                std::sort(g_top_images.begin(), g_top_images.end(),
                          [](const auto& a, const auto& b) { return a.vram_bytes > b.vram_bytes; });
                g_top_images.resize(32);
            }
        }
    } else {
        g_allocs.buf_allocs.fetch_add(1, std::memory_order_relaxed);
        g_allocs.buf_alloc_bytes.fetch_add(vram_bytes, std::memory_order_relaxed);
        const uint64_t live = g_allocs.buf_live_bytes.fetch_add(vram_bytes, std::memory_order_relaxed) + vram_bytes;
        UpdateAtomicPeak(g_allocs.buf_peak_bytes, live);
    }
}

void RecordGpuFree(bool is_image, uint64_t vram_bytes) {
    if (!Enabled()) return;
    if (is_image) {
        g_allocs.img_frees.fetch_add(1, std::memory_order_relaxed);
        g_allocs.img_free_bytes.fetch_add(vram_bytes, std::memory_order_relaxed);
        uint64_t cur = g_allocs.img_live_bytes.load(std::memory_order_relaxed);
        while (cur >= vram_bytes &&
               !g_allocs.img_live_bytes.compare_exchange_weak(cur, cur - vram_bytes, std::memory_order_relaxed)) {
        }
    } else {
        g_allocs.buf_frees.fetch_add(1, std::memory_order_relaxed);
        g_allocs.buf_free_bytes.fetch_add(vram_bytes, std::memory_order_relaxed);
        uint64_t cur = g_allocs.buf_live_bytes.load(std::memory_order_relaxed);
        while (cur >= vram_bytes &&
               !g_allocs.buf_live_bytes.compare_exchange_weak(cur, cur - vram_bytes, std::memory_order_relaxed)) {
        }
    }
}

void RecordStagingAlloc(uint64_t bytes) {
    if (!Enabled()) return;
    g_allocs.staging_requests.fetch_add(1, std::memory_order_relaxed);
    g_allocs.staging_bytes.fetch_add(bytes, std::memory_order_relaxed);
}

LastTranslateStats& ThreadLastTranslate() {
    static thread_local LastTranslateStats tls{};
    return tls;
}

Counters& GetCounters() {
    return g_counters;
}

void RecordBarrierShader(uint64_t pgm_hash, bool is_compute, uint32_t hazard_bits) {
    if (!Enabled() || pgm_hash == 0) return;
    const size_t start = static_cast<size_t>((pgm_hash ^ (pgm_hash >> 17) ^ (pgm_hash >> 33)) % MaxBarrierShaderSlots);
    for (size_t i = 0; i < MaxBarrierShaderSlots; ++i) {
        auto& slot = g_barrier_shaders[(start + i) % MaxBarrierShaderSlots];
        uint64_t cur = slot.hash.load(std::memory_order_acquire);
        if (cur == 0) {
            uint64_t expected = 0;
            if (slot.hash.compare_exchange_strong(expected, pgm_hash, std::memory_order_acq_rel)) {
                slot.is_compute.store(is_compute ? 1u : 0u, std::memory_order_relaxed);
                cur = pgm_hash;
            } else {
                cur = expected;
            }
        }
        if (cur == pgm_hash) {
            slot.flushes.fetch_add(1, std::memory_order_relaxed);
            if (hazard_bits & 1u) slot.raw.fetch_add(1, std::memory_order_relaxed);
            if (hazard_bits & 2u) slot.waw.fetch_add(1, std::memory_order_relaxed);
            if (hazard_bits & 4u) slot.war.fetch_add(1, std::memory_order_relaxed);
            if (hazard_bits & 8u) slot.img.fetch_add(1, std::memory_order_relaxed);
            return;
        }
    }
}

void RecordShader(const ShaderProfRecord& rec, const LastTranslateStats& tr) {
    if (!Enabled()) return;
    g_counters.sh_translated.fetch_add(1, std::memory_order_relaxed);
    if (rec.on_worker) {
        g_counters.sh_worker_compiles.fetch_add(1, std::memory_order_relaxed);
    } else {
        g_counters.sh_gpu_compiles.fetch_add(1, std::memory_order_relaxed);
    }
    g_counters.sh_spirv_emit_ns.fetch_add(rec.spirv_ns, std::memory_order_relaxed);
    g_counters.sh_vk_module_ns.fetch_add(rec.vk_module_ns, std::memory_order_relaxed);
    if (tr.valid) {
        g_counters.sh_decode_ns.fetch_add(tr.decode_ns, std::memory_order_relaxed);
        g_counters.sh_cfg_ns.fetch_add(tr.cfg_ns, std::memory_order_relaxed);
        g_counters.sh_ir_translate_ns.fetch_add(tr.ir_translate_ns, std::memory_order_relaxed);
        g_counters.sh_opt_unstructured_ns.fetch_add(tr.opt_unstructured_ns, std::memory_order_relaxed);
        g_counters.sh_structurize_ns.fetch_add(tr.structurize_ns, std::memory_order_relaxed);
        g_counters.sh_opt_structured_ns.fetch_add(tr.opt_structured_ns, std::memory_order_relaxed);
    }
    if (!ShaderProfileEnabled()) return;
    std::scoped_lock lk{g_mutex};
    if (g_shaders.size() < MaxShaderRecords) {
        g_shaders.push_back(rec);
    }
}

void RecordPipelineCreate(bool is_compute, bool on_worker, uint64_t ns) {
    if (!Enabled()) return;
    if (is_compute) {
        g_counters.sh_cs_pipes.fetch_add(1, std::memory_order_relaxed);
        g_counters.sh_vk_cs_pipe_ns.fetch_add(ns, std::memory_order_relaxed);
    } else {
        g_counters.sh_gfx_pipes.fetch_add(1, std::memory_order_relaxed);
        g_counters.sh_vk_gfx_pipe_ns.fetch_add(ns, std::memory_order_relaxed);
    }
    if (on_worker) {
        g_counters.sh_worker_compiles.fetch_add(1, std::memory_order_relaxed);
    } else {
        g_counters.sh_gpu_compiles.fetch_add(1, std::memory_order_relaxed);
    }
}

void RecordPipelineCacheLookup(bool is_compute, bool hit) {
    if (!Enabled()) return;
    if (is_compute) {
        (hit ? g_counters.pipe_cs_hits : g_counters.pipe_cs_misses)
            .fetch_add(1, std::memory_order_relaxed);
    } else {
        (hit ? g_counters.pipe_gfx_hits : g_counters.pipe_gfx_misses)
            .fetch_add(1, std::memory_order_relaxed);
    }
}

void RecordShaderCacheLookup(bool hit) {
    if (!Enabled()) return;
    (hit ? g_counters.sh_cache_hits : g_counters.sh_cache_misses)
        .fetch_add(1, std::memory_order_relaxed);
}

void RecordFrameInterval(double frame_ms) {
    if (!Enabled()) return;
    CriticalPathProviderFn cp_fn;
    {
        std::scoped_lock lk{g_mutex};
        cp_fn = g_critical_path_provider;
    }
    const CriticalPathSnapshot snap = cp_fn ? cp_fn() : CriticalPathSnapshot{};
    const uint64_t cur_draws = BbStats::draws.load(std::memory_order_relaxed);
    const uint64_t cur_evict = g_counters.tex_evictions.load(std::memory_order_relaxed);
    const uint64_t cur_vk_wait = g_counters.vk_timeline_wait_ns.load(std::memory_order_relaxed);
    const uint64_t cur_host_copy = BbStats::host_copies_wait_ns.load(std::memory_order_relaxed);
    const uint64_t cur_fault_wait = BbStats::fault_resolve_wait_ns.load(std::memory_order_relaxed);
    const uint64_t cur_sh_comp = g_counters.sh_vk_gfx_pipe_ns.load(std::memory_order_relaxed) +
                                 g_counters.sh_vk_cs_pipe_ns.load(std::memory_order_relaxed);

    std::scoped_lock lk{g_mutex};
    ++g_total_frames;
    if (frame_ms > 33.33) ++g_stutters_33ms;
    if (frame_ms > 50.0) ++g_stutters_50ms;
    if (g_frame_ms.size() < MaxFrameSamples) {
        g_frame_ms.push_back(frame_ms);
    } else {
        g_frame_ms[(g_total_frames - 1) % MaxFrameSamples] = frame_ms;
    }

    if (g_crit_prev.valid && frame_ms > 0.0) {
        const double cpu_per_ms = (snap.cycles_per_us > 1.0 ? snap.cycles_per_us : 3890.0) * 1000.0;
        auto dcyc = [](uint64_t cur, uint64_t prev) { return cur >= prev ? double(cur - prev) : 0.0; };
        auto dns = [](uint64_t cur, uint64_t prev) { return cur >= prev ? double(cur - prev) / 1e6 : 0.0; };

        FrameCritSample s{};
        s.frame_idx = g_total_frames;
        s.frame_ms = frame_ms;
        s.stage_a_drain_ms = dcyc(snap.drain_cycles, g_crit_prev.snap.drain_cycles) / cpu_per_ms;
        s.stage_b_busy_ms = dcyc(snap.busy_cycles, g_crit_prev.snap.busy_cycles) / cpu_per_ms;
        s.stage_b_bind_tex_ms = dcyc(snap.bind_tex_cycles, g_crit_prev.snap.bind_tex_cycles) / cpu_per_ms;
        s.stage_b_bind_buf_ms = dcyc(snap.bind_buf_cycles, g_crit_prev.snap.bind_buf_cycles) / cpu_per_ms;
        s.gpu_active_ms = std::max(0.0, snap.gpu_active_ms_total - g_crit_prev.snap.gpu_active_ms_total);
        s.gpu_idle_ms = std::max(0.0, snap.gpu_idle_ms_total - g_crit_prev.snap.gpu_idle_ms_total);
        s.vk_wait_ms = dns(cur_vk_wait, g_crit_prev.vk_wait_ns);
        s.host_copy_wait_ms = dns(cur_host_copy, g_crit_prev.host_copy_wait_ns);
        s.fault_wait_ms = dns(cur_fault_wait, g_crit_prev.fault_wait_ns);
        s.shader_compile_ms = dns(cur_sh_comp, g_crit_prev.shader_compile_ns);
        s.other_ms = std::max(0.0, frame_ms - std::max(s.stage_b_busy_ms, s.gpu_active_ms));
        s.draws = cur_draws >= g_crit_prev.draws ? (cur_draws - g_crit_prev.draws) : 0;
        s.evictions = cur_evict >= g_crit_prev.evictions ? (cur_evict - g_crit_prev.evictions) : 0;

        const std::array<double, NumCritStages> vals = {
            s.stage_b_busy_ms, s.stage_a_drain_ms, s.gpu_active_ms, s.vk_wait_ms,
            s.host_copy_wait_ms, s.fault_wait_ms, s.shader_compile_ms, s.other_ms,
        };
        size_t best = 7;
        double best_v = vals[7];
        for (size_t i = 0; i < 7; ++i) {
            if (vals[i] > best_v) {
                best_v = vals[i];
                best = i;
            }
        }
        s.dominant = kCritStageNames[best];
        g_crit_hits[best]++;
        for (size_t i = 0; i < NumCritStages; ++i) {
            g_crit_sum_ms[i] += vals[i];
        }
        ++g_crit_frames;

        if (g_slowest_frames.size() < MaxSlowestFrames || s.frame_ms > g_slowest_frames.back().frame_ms) {
            if (g_slowest_frames.size() < MaxSlowestFrames) {
                g_slowest_frames.push_back(s);
            } else {
                g_slowest_frames.back() = s;
            }
            std::sort(g_slowest_frames.begin(), g_slowest_frames.end(),
                      [](const auto& a, const auto& b) { return a.frame_ms > b.frame_ms; });
        }
    }

    g_crit_prev.valid = true;
    g_crit_prev.snap = snap;
    g_crit_prev.draws = cur_draws;
    g_crit_prev.evictions = cur_evict;
    g_crit_prev.vk_wait_ns = cur_vk_wait;
    g_crit_prev.host_copy_wait_ns = cur_host_copy;
    g_crit_prev.fault_wait_ns = cur_fault_wait;
    g_crit_prev.shader_compile_ns = cur_sh_comp;
}

void RecordFaultBucket(uint32_t bucket, uint64_t us) {
    if (bucket < g_fault_buckets.size()) {
        g_fault_buckets[bucket].fetch_add(1, std::memory_order_relaxed);
    }
    uint64_t seen = g_fault_longest_us.load(std::memory_order_relaxed);
    while (us > seen && !g_fault_longest_us.compare_exchange_weak(seen, us)) {
    }
}

void RecordWait(const char* kind, uint64_t ns) {
    if (!WaitStatsEnabled() || !kind || !kind[0]) return;
    std::scoped_lock lk{g_mutex};
    auto& e = g_waits[kind];
    ++e.count;
    e.total_ns += ns;
    if (ns > e.max_ns) e.max_ns = ns;
}

void SetGpuPassesJsonProvider(JsonProviderFn fn) {
    std::scoped_lock lk{g_mutex};
    g_gpu_passes_provider = std::move(fn);
}

void SetDrawPipeJsonProvider(JsonProviderFn fn) {
    std::scoped_lock lk{g_mutex};
    g_draw_pipe_provider = std::move(fn);
}

void SetDrawPhasesJsonProvider(JsonProviderFn fn) {
    std::scoped_lock lk{g_mutex};
    g_draw_phases_provider = std::move(fn);
}

void SetVramJsonProvider(JsonProviderFn fn) {
    std::scoped_lock lk{g_mutex};
    g_vram_provider = std::move(fn);
}

void MaybePeriodicFlush() {
    const char* dir = ProfileDir();
    if (!dir) return;
    const auto now = std::chrono::steady_clock::now();
    if (now - g_last_flush_time < std::chrono::seconds(10)) return;
    g_last_flush_time = now;
    Flush(dir);
}

void Flush(const char* dir) {
    const char* use_dir = (dir && dir[0]) ? dir : ProfileDir();
    if (!use_dir) return;
    bool expected = false;
    if (!g_flushing.compare_exchange_strong(expected, true)) return;

    std::error_code ec;
    std::filesystem::create_directories(use_dir, ec);

    // Snapshot under lock so providers never deadlock with g_mutex.
    std::vector<double> frames_copy;
    uint64_t total_frames = 0, stutters33 = 0, stutters50 = 0;
    std::vector<ShaderProfRecord> shaders_copy;
    std::unordered_map<std::string, WaitEntry> waits_copy;
    std::vector<PipelineHwRecord> hw_copy;
    std::vector<TopImageAlloc> top_imgs_copy;
    std::array<uint64_t, NumCritStages> crit_hits_copy{};
    std::array<double, NumCritStages> crit_sum_copy{};
    uint64_t crit_frames_copy = 0;
    std::vector<FrameCritSample> slowest_copy;
    JsonProviderFn gpu_fn, pipe_fn, phases_fn, vram_fn;
    {
        std::scoped_lock lk{g_mutex};
        frames_copy = g_frame_ms;
        total_frames = g_total_frames;
        stutters33 = g_stutters_33ms;
        stutters50 = g_stutters_50ms;
        shaders_copy = g_shaders;
        waits_copy = g_waits;
        hw_copy = g_pipeline_hw;
        top_imgs_copy = g_top_images;
        crit_hits_copy = g_crit_hits;
        crit_sum_copy = g_crit_sum_ms;
        crit_frames_copy = g_crit_frames;
        slowest_copy = g_slowest_frames;
        gpu_fn = g_gpu_passes_provider;
        pipe_fn = g_draw_pipe_provider;
        phases_fn = g_draw_phases_provider;
        vram_fn = g_vram_provider;
    }

    const std::string gpu_json = gpu_fn ? gpu_fn() : "null";
    const std::string pipe_json = pipe_fn ? pipe_fn() : "null";
    const std::string phases_json = phases_fn ? phases_fn() : "null";
    const std::string vram_json = vram_fn ? vram_fn() : "null";

    const std::string final_path = std::string(use_dir) + "/bbgpu_profile.json";
    const std::string tmp_path = final_path + ".tmp";
    FILE* fp = std::fopen(tmp_path.c_str(), "wb");
    if (!fp) {
        g_flushing.store(false);
        return;
    }

    const double elapsed_s = std::chrono::duration<double>(
                                 std::chrono::steady_clock::now() - g_start_time)
                                 .count();

    // Frame percentiles
    double f_mean = 0, f_std = 0, f_p50 = 0, f_p95 = 0, f_p99 = 0, f_p999 = 0, f_max = 0;
    if (!frames_copy.empty()) {
        std::sort(frames_copy.begin(), frames_copy.end());
        double sum = 0, sq = 0;
        for (double v : frames_copy) { sum += v; sq += v * v; }
        const size_t n = frames_copy.size();
        f_mean = sum / double(n);
        f_std = std::sqrt(std::max(0.0, sq / double(n) - f_mean * f_mean));
        auto pct = [&](double p) {
            size_t idx = size_t(std::min(double(n - 1), p * double(n - 1)));
            return frames_copy[idx];
        };
        f_p50 = pct(0.50);
        f_p95 = pct(0.95);
        f_p99 = pct(0.99);
        f_p999 = pct(0.999);
        f_max = frames_copy.back();
    }

    const auto& c = g_counters;
    const uint64_t draws = BbStats::draws.load(std::memory_order_relaxed);
    const uint64_t dispatches = BbStats::dispatches.load(std::memory_order_relaxed);
    const uint64_t subs = BbStats::submissions.load(std::memory_order_relaxed);
    const uint64_t gpu_user_us = BbStats::gpu_user_us.load(std::memory_order_relaxed);
    const uint64_t gpu_sys_us = BbStats::gpu_sys_us.load(std::memory_order_relaxed);

    std::fprintf(fp, "{\n");
    std::fprintf(fp, "  \"elapsed_s\": %.3f,\n", elapsed_s);
    std::fprintf(fp, "  \"frame\": {\n");
    std::fprintf(fp, "    \"total_frames\": %llu,\n", (unsigned long long)total_frames);
    std::fprintf(fp, "    \"samples\": %zu,\n", frames_copy.size());
    std::fprintf(fp, "    \"avg_fps\": %.2f,\n", (elapsed_s > 0.0) ? (double(total_frames) / elapsed_s) : 0.0);
    std::fprintf(fp, "    \"mean_ms\": %.3f, \"stddev_ms\": %.3f, \"p50_ms\": %.3f, \"p95_ms\": %.3f, \"p99_ms\": %.3f, \"p999_ms\": %.3f, \"max_ms\": %.3f,\n",
                 f_mean, f_std, f_p50, f_p95, f_p99, f_p999, f_max);
    std::fprintf(fp, "    \"stutters_gt33ms\": %llu, \"stutters_gt50ms\": %llu,\n",
                 (unsigned long long)stutters33, (unsigned long long)stutters50);
    std::fprintf(fp, "    \"total_draws\": %llu, \"total_dispatches\": %llu, \"total_submissions\": %llu,\n",
                 (unsigned long long)draws, (unsigned long long)dispatches, (unsigned long long)subs);
    std::fprintf(fp, "    \"gpu_thread_user_ms\": %.3f, \"gpu_thread_sys_ms\": %.3f,\n",
                 double(gpu_user_us) / 1e3, double(gpu_sys_us) / 1e3);
    std::fprintf(fp, "    \"gpu_thread_us_per_draw\": %.3f,\n",
                 draws ? double(gpu_user_us + gpu_sys_us) / double(draws) : 0.0);
    std::fprintf(fp, "    \"gpu_idle_ms\": %.3f,\n", double(BbStats::gpu_idle_ns.load(std::memory_order_relaxed)) / 1e6);
    std::fprintf(fp, "    \"sync_recording_ms\": %.3f, \"host_copies_wait_ms\": %.3f, \"host_copy_waits\": %llu,\n",
                 double(BbStats::sync_recording_ns.load(std::memory_order_relaxed)) / 1e6,
                 double(BbStats::host_copies_wait_ns.load(std::memory_order_relaxed)) / 1e6,
                 (unsigned long long)BbStats::host_copy_waits.load(std::memory_order_relaxed));
    std::fprintf(fp, "    \"copy_threads_wait_ms\": %.3f, \"tick_wait_ms\": %.3f,\n",
                 double(BbStats::copy_threads_wait_ns.load(std::memory_order_relaxed)) / 1e6,
                 double(BbStats::tick_wait_ns.load(std::memory_order_relaxed)) / 1e6);
    std::fprintf(fp, "    \"t_resident_ms\": %.3f, \"t_protect_ms\": %.3f, \"t_image_create_ms\": %.3f, \"t_refresh_ms\": %.3f, \"t_staging_ms\": %.3f, \"t_host_wait_ms\": %.3f\n",
                 double(BbStats::t_resident.load(std::memory_order_relaxed)) / 1e6,
                 double(BbStats::t_protect.load(std::memory_order_relaxed)) / 1e6,
                 double(BbStats::t_image_create.load(std::memory_order_relaxed)) / 1e6,
                 double(BbStats::t_refresh.load(std::memory_order_relaxed)) / 1e6,
                 double(BbStats::t_staging.load(std::memory_order_relaxed)) / 1e6,
                 double(BbStats::t_host_wait.load(std::memory_order_relaxed)) / 1e6);
    std::fprintf(fp, "  },\n");

    std::fprintf(fp, "  \"gpu_passes\": %s,\n", gpu_json.c_str());
    std::fprintf(fp, "  \"draw_pipe\": %s,\n", pipe_json.c_str());
    std::fprintf(fp, "  \"draw_phases\": %s,\n", phases_json.c_str());
    std::fprintf(fp, "  \"vram\": %s,\n", vram_json.c_str());

    // Shader translation & basic block stats
    std::fprintf(fp, "  \"shaders\": {\n");
    std::fprintf(fp, "    \"translated\": %llu, \"worker_compiles\": %llu, \"gpu_thread_compiles\": %llu,\n",
                 (unsigned long long)c.sh_translated.load(),
                 (unsigned long long)c.sh_worker_compiles.load(),
                 (unsigned long long)c.sh_gpu_compiles.load());
    std::fprintf(fp, "    \"shader_cache_hits\": %llu, \"shader_cache_misses\": %llu,\n",
                 (unsigned long long)c.sh_cache_hits.load(),
                 (unsigned long long)c.sh_cache_misses.load());
    std::fprintf(fp, "    \"gfx_pipelines_created\": %llu, \"cs_pipelines_created\": %llu,\n",
                 (unsigned long long)c.sh_gfx_pipes.load(),
                 (unsigned long long)c.sh_cs_pipes.load());
    std::fprintf(fp, "    \"pipe_gfx_hits\": %llu, \"pipe_gfx_misses\": %llu, \"pipe_cs_hits\": %llu, \"pipe_cs_misses\": %llu,\n",
                 (unsigned long long)c.pipe_gfx_hits.load(),
                 (unsigned long long)c.pipe_gfx_misses.load(),
                 (unsigned long long)c.pipe_cs_hits.load(),
                 (unsigned long long)c.pipe_cs_misses.load());
    std::fprintf(fp, "    \"pass_times_ms\": {\n");
    std::fprintf(fp, "      \"decode\": %.3f, \"cfg\": %.3f, \"ir_translate\": %.3f, \"opt_unstructured\": %.3f, \"structurize\": %.3f, \"opt_structured\": %.3f, \"spirv_emit\": %.3f, \"vk_shader_module\": %.3f, \"vk_gfx_pipeline\": %.3f, \"vk_cs_pipeline\": %.3f\n",
                 double(c.sh_decode_ns.load()) / 1e6,
                 double(c.sh_cfg_ns.load()) / 1e6,
                 double(c.sh_ir_translate_ns.load()) / 1e6,
                 double(c.sh_opt_unstructured_ns.load()) / 1e6,
                 double(c.sh_structurize_ns.load()) / 1e6,
                 double(c.sh_opt_structured_ns.load()) / 1e6,
                 double(c.sh_spirv_emit_ns.load()) / 1e6,
                 double(c.sh_vk_module_ns.load()) / 1e6,
                 double(c.sh_vk_gfx_pipe_ns.load()) / 1e6,
                 double(c.sh_vk_cs_pipe_ns.load()) / 1e6);
    std::fprintf(fp, "    },\n");

    // Stage aggregates & permutation map
    std::unordered_map<uint64_t, uint32_t> perm_counts;
    struct StageAgg { uint64_t count = 0, gcn_insns = 0, gcn_bbs = 0, ir_bbs = 0, ir_insns = 0, spv_words = 0, total_ns = 0; };
    std::unordered_map<uint32_t, StageAgg> by_stage;
    for (const auto& s : shaders_copy) {
        perm_counts[s.pgm_hash]++;
        auto& a = by_stage[s.hw_stage];
        a.count++;
        a.gcn_insns += s.gcn_insns;
        a.gcn_bbs += s.gcn_bbs;
        a.ir_bbs += s.ir_bbs_post;
        a.ir_insns += s.ir_insns;
        a.spv_words += s.spirv_words;
        a.total_ns += s.translate_ns + s.spirv_ns + s.vk_module_ns;
    }
    std::fprintf(fp, "    \"by_stage\": [\n");
    size_t st_i = 0;
    for (const auto& [st, a] : by_stage) {
        std::fprintf(fp, "      {\"stage\": \"%s\", \"count\": %llu, \"gcn_insns\": %llu, \"gcn_bbs\": %llu, \"ir_bbs\": %llu, \"ir_insns\": %llu, \"spirv_words\": %llu, \"total_ms\": %.3f}%s\n",
                     HwStageName(st), (unsigned long long)a.count,
                     (unsigned long long)a.gcn_insns, (unsigned long long)a.gcn_bbs,
                     (unsigned long long)a.ir_bbs, (unsigned long long)a.ir_insns,
                     (unsigned long long)a.spv_words, double(a.total_ns) / 1e6,
                     (++st_i < by_stage.size()) ? "," : "");
    }
    std::fprintf(fp, "    ],\n");

    std::sort(shaders_copy.begin(), shaders_copy.end(), [](const auto& a, const auto& b) {
        return (a.translate_ns + a.spirv_ns + a.vk_module_ns) >
               (b.translate_ns + b.spirv_ns + b.vk_module_ns);
    });
    const size_t emit_sh = std::min<size_t>(shaders_copy.size(), 60);
    std::fprintf(fp, "    \"top_shaders\": [\n");
    for (size_t i = 0; i < emit_sh; ++i) {
        const auto& s = shaders_copy[i];
        std::fprintf(fp, "      {\"hash\": \"0x%016llx\", \"stage\": \"%s\", \"perm\": %u, \"gcn_insns\": %u, \"gcn_bbs\": %u, \"ir_bbs_pre\": %u, \"ir_bbs_post\": %u, \"ir_insns\": %u, \"spirv_words\": %u, \"bufs\": %u, \"imgs\": %u, \"samps\": %u, \"shared\": %u, \"deriv\": %u, \"discard\": %u, \"worker\": %u, \"translate_ms\": %.3f, \"spirv_ms\": %.3f, \"vk_mod_ms\": %.3f}%s\n",
                     (unsigned long long)s.pgm_hash, HwStageName(s.hw_stage), s.perm_idx,
                     s.gcn_insns, s.gcn_bbs, s.ir_bbs_pre, s.ir_bbs_post, s.ir_insns,
                     s.spirv_words, s.num_buffers, s.num_images, s.num_samplers,
                     s.uses_shared_mem, s.uses_derivatives, s.uses_discard, s.on_worker,
                     double(s.translate_ns) / 1e6, double(s.spirv_ns) / 1e6, double(s.vk_module_ns) / 1e6,
                     (i + 1 < emit_sh) ? "," : "");
    }
    std::fprintf(fp, "    ]\n");
    std::fprintf(fp, "  },\n");

    // DMA & CPU<->GPU<->RAM sync stats
    std::fprintf(fp, "  \"dma_sync\": {\n");
    std::fprintf(fp, "    \"image_upload_bytes\": %llu, \"buffer_upload_bytes\": %llu, \"images_registered\": %llu,\n",
                 (unsigned long long)BbStats::image_upload_bytes.load(std::memory_order_relaxed),
                 (unsigned long long)BbStats::buffer_upload_bytes.load(std::memory_order_relaxed),
                 (unsigned long long)BbStats::images_registered.load(std::memory_order_relaxed));
    std::fprintf(fp, "    \"dma_copy_count\": %llu, \"dma_copy_bytes\": %llu, \"dma_fill_count\": %llu, \"dma_fill_bytes\": %llu,\n",
                 (unsigned long long)c.dma_copy_count.load(), (unsigned long long)c.dma_copy_bytes.load(),
                 (unsigned long long)c.dma_fill_count.load(), (unsigned long long)c.dma_fill_bytes.load());
    std::fprintf(fp, "    \"dma_gds_count\": %llu, \"dma_gds_bytes\": %llu, \"dma_prefetch_count\": %llu, \"copy_data_count\": %llu,\n",
                 (unsigned long long)c.dma_gds_count.load(), (unsigned long long)c.dma_gds_bytes.load(),
                 (unsigned long long)c.dma_prefetch_count.load(), (unsigned long long)c.copy_data_count.load());
    std::fprintf(fp, "    \"write_data_count\": %llu, \"write_data_bytes\": %llu, \"eop_count\": %llu, \"eos_count\": %llu,\n",
                 (unsigned long long)c.write_data_count.load(), (unsigned long long)c.write_data_bytes.load(),
                 (unsigned long long)c.eop_count.load(), (unsigned long long)c.eos_count.load());
    std::fprintf(fp, "    \"download_buffer_count\": %llu, \"download_buffer_bytes\": %llu,\n",
                 (unsigned long long)c.download_buffer_count.load(), (unsigned long long)c.download_buffer_bytes.load());
    std::fprintf(fp, "    \"download_image_count\": %llu, \"download_image_bytes\": %llu,\n",
                 (unsigned long long)c.download_image_count.load(), (unsigned long long)c.download_image_bytes.load());
    std::fprintf(fp, "    \"tracker_faults\": %llu, \"dead_gpu_drops\": %llu, \"gpu_merges\": %llu, \"gpu_read_backs\": %llu,\n",
                 (unsigned long long)BbStats::tracker_faults.load(std::memory_order_relaxed),
                 (unsigned long long)BbStats::dead_gpu_drops.load(std::memory_order_relaxed),
                 (unsigned long long)BbStats::gpu_merges.load(std::memory_order_relaxed),
                 (unsigned long long)BbStats::gpu_read_backs.load(std::memory_order_relaxed));
    std::fprintf(fp, "    \"gpu_side_downloads\": %llu, \"gpu_side_download_ms\": %.3f,\n",
                 (unsigned long long)BbStats::gpu_side_downloads.load(std::memory_order_relaxed),
                 double(BbStats::gpu_side_download_ns.load(std::memory_order_relaxed)) / 1e6);
    std::fprintf(fp, "    \"fault_resolves\": %llu, \"fault_resolve_wait_ms\": %.3f, \"fault_resolve_run_ms\": %.3f,\n",
                 (unsigned long long)BbStats::fault_resolves.load(std::memory_order_relaxed),
                 double(BbStats::fault_resolve_wait_ns.load(std::memory_order_relaxed)) / 1e6,
                 double(BbStats::fault_resolve_run_ns.load(std::memory_order_relaxed)) / 1e6);
    std::fprintf(fp, "    \"read_faults\": %llu, \"read_faults_ms\": %.3f, \"write_faults_ms\": %.3f, \"gpu_signal_faults\": %llu,\n",
                 (unsigned long long)BbStats::read_faults.load(std::memory_order_relaxed),
                 double(BbStats::t_read_faults.load(std::memory_order_relaxed)) / 1e6,
                 double(BbStats::t_write_faults.load(std::memory_order_relaxed)) / 1e6,
                 (unsigned long long)BbStats::gpu_signal_faults.load(std::memory_order_relaxed));
    std::fprintf(fp, "    \"protect_calls\": %llu, \"protect_pages\": %llu, \"protect_revoke_calls\": %llu, \"protect_revoke_pages\": %llu,\n",
                 (unsigned long long)BbStats::protect_calls.load(std::memory_order_relaxed),
                 (unsigned long long)BbStats::protect_pages.load(std::memory_order_relaxed),
                 (unsigned long long)BbStats::protect_revoke_calls.load(std::memory_order_relaxed),
                 (unsigned long long)BbStats::protect_revoke_pages.load(std::memory_order_relaxed));
    std::fprintf(fp, "    \"copy_bytes\": %llu, \"copy_thread_ms\": %.3f, \"copy_cpu_ms\": %.3f,\n",
                 (unsigned long long)BbStats::copy_bytes.load(std::memory_order_relaxed),
                 double(BbStats::t_copy.load(std::memory_order_relaxed)) / 1e6,
                 double(BbStats::t_copy_cpu.load(std::memory_order_relaxed)) / 1e6);
    std::fprintf(fp, "    \"vk_queue_submits\": %llu, \"vk_timeline_waits\": %llu, \"vk_timeline_wait_ms\": %.3f,\n",
                 (unsigned long long)c.vk_queue_submits.load(),
                 (unsigned long long)c.vk_timeline_waits.load(),
                 double(c.vk_timeline_wait_ns.load()) / 1e6);
    std::fprintf(fp, "    \"vk_barriers_mem\": %llu, \"vk_barriers_img\": %llu, \"vk_barrier_flushes\": %llu, \"vk_copy_barriers\": %llu,\n",
                 (unsigned long long)c.vk_barriers_mem.load(),
                 (unsigned long long)c.vk_barriers_img.load(),
                 (unsigned long long)c.vk_barrier_flushes.load(),
                 (unsigned long long)c.vk_copy_barriers.load());
    std::fprintf(fp, "    \"tex_evictions\": %llu, \"tex_eviction_writebacks\": %llu, \"tex_registered_guest_mib\": %.2f, \"tex_total_used_mib\": %.2f, \"tex_pressure_mib\": %.2f, \"tex_critical_mib\": %.2f,\n",
                 (unsigned long long)c.tex_evictions.load(),
                 (unsigned long long)c.tex_eviction_writebacks.load(),
                 double(c.tex_registered_guest_bytes.load()) / (1024.0 * 1024.0),
                 double(c.tex_total_used_bytes.load()) / (1024.0 * 1024.0),
                 double(c.tex_pressure_bytes.load()) / (1024.0 * 1024.0),
                 double(c.tex_critical_bytes.load()) / (1024.0 * 1024.0));
    std::fprintf(fp, "    \"fault_buckets_us\": {\"lt10\": %llu, \"lt100\": %llu, \"lt1000\": %llu, \"lt5000\": %llu, \"lt20000\": %llu, \"ge20000\": %llu, \"longest_us\": %llu}\n",
                 (unsigned long long)g_fault_buckets[0].load(),
                 (unsigned long long)g_fault_buckets[1].load(),
                 (unsigned long long)g_fault_buckets[2].load(),
                 (unsigned long long)g_fault_buckets[3].load(),
                 (unsigned long long)g_fault_buckets[4].load(),
                 (unsigned long long)g_fault_buckets[5].load(),
                 (unsigned long long)g_fault_longest_us.load());
    std::fprintf(fp, "  },\n");

    std::fprintf(fp, "  \"barrier_stats\": {\n");
    std::fprintf(fp, "    \"flushes_by_site\": {\"draw\": %llu, \"dispatch\": %llu, \"indirect\": %llu, \"copy_buf\": %llu, \"img_xfer\": %llu, \"submit\": %llu, \"other\": %llu},\n",
                 (unsigned long long)c.vk_barrier_flushes_by_site[static_cast<size_t>(BarrierSite::Draw)].load(std::memory_order_relaxed),
                 (unsigned long long)c.vk_barrier_flushes_by_site[static_cast<size_t>(BarrierSite::Dispatch)].load(std::memory_order_relaxed),
                 (unsigned long long)c.vk_barrier_flushes_by_site[static_cast<size_t>(BarrierSite::Indirect)].load(std::memory_order_relaxed),
                 (unsigned long long)c.vk_barrier_flushes_by_site[static_cast<size_t>(BarrierSite::CopyBuf)].load(std::memory_order_relaxed),
                 (unsigned long long)c.vk_barrier_flushes_by_site[static_cast<size_t>(BarrierSite::ImgXfer)].load(std::memory_order_relaxed),
                 (unsigned long long)c.vk_barrier_flushes_by_site[static_cast<size_t>(BarrierSite::Submit)].load(std::memory_order_relaxed),
                 (unsigned long long)c.vk_barrier_flushes_by_site[static_cast<size_t>(BarrierSite::Other)].load(std::memory_order_relaxed));
    std::fprintf(fp, "    \"flushes_mem_write\": %llu, \"flushes_mem_war_only\": %llu, \"flushes_img_only\": %llu,\n",
                 (unsigned long long)c.vk_barrier_flushes_mem_write.load(std::memory_order_relaxed),
                 (unsigned long long)c.vk_barrier_flushes_mem_war_only.load(std::memory_order_relaxed),
                 (unsigned long long)c.vk_barrier_flushes_img_only.load(std::memory_order_relaxed));
    std::fprintf(fp, "    \"raw_hits\": %llu, \"waw_hits\": %llu, \"war_hits\": %llu, \"waw_coalesced\": %llu, \"stream_buf_skips\": %llu, \"pm4_acquire_mem\": %llu, \"pm4_cs_flushes\": %llu,\n",
                 (unsigned long long)c.vk_barrier_raw_hits.load(std::memory_order_relaxed),
                 (unsigned long long)c.vk_barrier_waw_hits.load(std::memory_order_relaxed),
                 (unsigned long long)c.vk_barrier_war_hits.load(std::memory_order_relaxed),
                 (unsigned long long)c.vk_barrier_waw_coalesced.load(std::memory_order_relaxed),
                 (unsigned long long)c.vk_barrier_stream_skips.load(std::memory_order_relaxed),
                 (unsigned long long)c.pm4_acquire_mem_count.load(std::memory_order_relaxed),
                 (unsigned long long)c.pm4_cs_flush_count.load(std::memory_order_relaxed));
    struct BarrierShaderSnap {
        uint64_t hash;
        bool is_compute;
        uint64_t flushes, raw, waw, war, img;
    };
    std::vector<BarrierShaderSnap> bsnaps;
    bsnaps.reserve(MaxBarrierShaderSlots);
    for (const auto& slot : g_barrier_shaders) {
        const uint64_t h = slot.hash.load(std::memory_order_acquire);
        if (h == 0) continue;
        bsnaps.push_back({
            h,
            slot.is_compute.load(std::memory_order_relaxed) != 0,
            slot.flushes.load(std::memory_order_relaxed),
            slot.raw.load(std::memory_order_relaxed),
            slot.waw.load(std::memory_order_relaxed),
            slot.war.load(std::memory_order_relaxed),
            slot.img.load(std::memory_order_relaxed),
        });
    }
    std::sort(bsnaps.begin(), bsnaps.end(), [](const auto& a, const auto& b) {
        return a.flushes > b.flushes;
    });
    const size_t emit_bs = std::min<size_t>(bsnaps.size(), 20);
    std::fprintf(fp, "    \"top_shaders\": [\n");
    for (size_t i = 0; i < emit_bs; ++i) {
        const auto& s = bsnaps[i];
        std::fprintf(fp, "      {\"hash\": \"0x%016llx\", \"is_compute\": %s, \"flushes\": %llu, \"raw\": %llu, \"waw\": %llu, \"war\": %llu, \"img\": %llu}%s\n",
                     (unsigned long long)s.hash,
                     s.is_compute ? "true" : "false",
                     (unsigned long long)s.flushes,
                     (unsigned long long)s.raw,
                     (unsigned long long)s.waw,
                     (unsigned long long)s.war,
                     (unsigned long long)s.img,
                     (i + 1 < emit_bs) ? "," : "");
    }
    std::fprintf(fp, "    ]\n");
    std::fprintf(fp, "  },\n");

    std::fprintf(fp, "  \"waits\": [\n");
    std::vector<std::pair<std::string, WaitEntry>> wvec(waits_copy.begin(), waits_copy.end());
    std::sort(wvec.begin(), wvec.end(), [](const auto& a, const auto& b) {
        return a.second.total_ns > b.second.total_ns;
    });
    for (size_t i = 0; i < wvec.size(); ++i) {
        std::fprintf(fp, "    {\"kind\": ");
        WriteEscaped(fp, wvec[i].first);
        std::fprintf(fp, ", \"count\": %llu, \"total_ms\": %.3f, \"max_ms\": %.3f}%s\n",
                     (unsigned long long)wvec[i].second.count,
                     double(wvec[i].second.total_ns) / 1e6,
                     double(wvec[i].second.max_ns) / 1e6,
                     (i + 1 < wvec.size()) ? "," : "");
    }
    std::fprintf(fp, "  ],\n");

    // GPU pipeline hardware stats (VK_KHR_pipeline_executable_properties)
    std::sort(hw_copy.begin(), hw_copy.end(), [](const auto& a, const auto& b) {
        if (a.theo_occupancy_pct != b.theo_occupancy_pct) {
            return a.theo_occupancy_pct < b.theo_occupancy_pct;
        }
        return a.vgprs_used > b.vgprs_used;
    });
    const size_t emit_hw = std::min<size_t>(hw_copy.size(), 128);
    std::fprintf(fp, "  \"gpu_hw_pipelines\": [\n");
    for (size_t i = 0; i < emit_hw; ++i) {
        const auto& h = hw_copy[i];
        std::fprintf(fp, "    {\"is_compute\": %s, \"vs_hash\": \"0x%016llx\", \"ps_or_cs_hash\": \"0x%016llx\", \"stage\": ",
                     h.is_compute ? "true" : "false",
                     (unsigned long long)h.vs_hash,
                     (unsigned long long)h.ps_or_cs_hash);
        WriteEscaped(fp, h.stage_name);
        std::fprintf(fp, ", \"exec\": ");
        WriteEscaped(fp, h.exec_name);
        std::fprintf(fp, ", \"subgroup\": %u, \"vgprs\": %u, \"vgprs_avail\": %u, \"sgprs\": %u, \"sgprs_avail\": %u, "
                         "\"lds_bytes\": %u, \"lds_avail\": %u, \"scratch_bytes\": %u, \"isa_bytes\": %u, \"occupancy_pct\": %.1f}%s\n",
                     h.subgroup_size, h.vgprs_used, h.vgprs_avail, h.sgprs_used, h.sgprs_avail,
                     h.lds_bytes, h.lds_avail, h.scratch_bytes, h.isa_bytes, h.theo_occupancy_pct,
                     (i + 1 < emit_hw) ? "," : "");
    }
    std::fprintf(fp, "  ],\n");

    // Critical path per frame
    std::fprintf(fp, "  \"critical_path\": {\"frames\": %llu, \"stages\": [\n",
                 (unsigned long long)crit_frames_copy);
    for (size_t i = 0; i < NumCritStages; ++i) {
        const double mean = crit_frames_copy ? (crit_sum_copy[i] / double(crit_frames_copy)) : 0.0;
        std::fprintf(fp, "    {\"stage\": \"%s\", \"mean_ms\": %.3f, \"total_ms\": %.3f, \"critical_hits\": %llu}%s\n",
                     kCritStageNames[i], mean, crit_sum_copy[i],
                     (unsigned long long)crit_hits_copy[i],
                     (i + 1 < NumCritStages) ? "," : "");
    }
    std::fprintf(fp, "  ], \"slowest_frames\": [\n");
    for (size_t i = 0; i < slowest_copy.size(); ++i) {
        const auto& f = slowest_copy[i];
        std::fprintf(fp, "    {\"frame\": %llu, \"frame_ms\": %.3f, \"dominant\": \"%s\", \"stage_a_drain_ms\": %.3f, "
                         "\"stage_b_busy_ms\": %.3f, \"bind_tex_ms\": %.3f, \"bind_buf_ms\": %.3f, "
                         "\"gpu_active_ms\": %.3f, \"gpu_idle_ms\": %.3f, \"vk_wait_ms\": %.3f, "
                         "\"host_copy_ms\": %.3f, \"fault_wait_ms\": %.3f, \"shader_compile_ms\": %.3f, "
                         "\"draws\": %llu, \"evictions\": %llu}%s\n",
                     (unsigned long long)f.frame_idx, f.frame_ms, f.dominant,
                     f.stage_a_drain_ms, f.stage_b_busy_ms, f.stage_b_bind_tex_ms, f.stage_b_bind_buf_ms,
                     f.gpu_active_ms, f.gpu_idle_ms, f.vk_wait_ms, f.host_copy_wait_ms,
                     f.fault_wait_ms, f.shader_compile_ms,
                     (unsigned long long)f.draws, (unsigned long long)f.evictions,
                     (i + 1 < slowest_copy.size()) ? "," : "");
    }
    std::fprintf(fp, "  ]},\n");

    // Internal lock profiling
    const size_t nlocks = g_lock_count.load(std::memory_order_acquire);
    std::fprintf(fp, "  \"locks\": [\n");
    for (size_t i = 0; i < nlocks; ++i) {
        const auto& lk = g_locks[i];
        std::fprintf(fp, "    {\"name\": ");
        WriteEscaped(fp, lk.name ? lk.name : "");
        std::fprintf(fp, ", \"acquires\": %llu, \"contentions\": %llu, \"wait_ms\": %.3f, \"max_wait_ms\": %.3f, "
                         "\"hold_ms\": %.3f, \"max_hold_ms\": %.3f, \"top_owner_tid\": %u, \"top_waiter_tid\": %u}%s\n",
                     (unsigned long long)lk.acquires.load(std::memory_order_relaxed),
                     (unsigned long long)lk.contentions.load(std::memory_order_relaxed),
                     double(lk.total_wait_ns.load(std::memory_order_relaxed)) / 1e6,
                     double(lk.max_wait_ns.load(std::memory_order_relaxed)) / 1e6,
                     double(lk.total_hold_ns.load(std::memory_order_relaxed)) / 1e6,
                     double(lk.max_hold_ns.load(std::memory_order_relaxed)) / 1e6,
                     lk.top_owner_tid.load(std::memory_order_relaxed),
                     lk.top_waiter_tid.load(std::memory_order_relaxed),
                     (i + 1 < nlocks) ? "," : "");
    }
    std::fprintf(fp, "  ],\n");

    // GPU / VMA / Staging allocation profiling
    std::sort(top_imgs_copy.begin(), top_imgs_copy.end(),
              [](const auto& a, const auto& b) { return a.vram_bytes > b.vram_bytes; });
    const size_t emit_imgs = std::min<size_t>(top_imgs_copy.size(), 25);
    std::fprintf(fp, "  \"allocations\": {\n");
    std::fprintf(fp, "    \"images\": {\"allocs\": %llu, \"frees\": %llu, \"alloc_mib\": %.2f, \"free_mib\": %.2f, \"live_mib\": %.2f, \"peak_mib\": %.2f},\n",
                 (unsigned long long)g_allocs.img_allocs.load(),
                 (unsigned long long)g_allocs.img_frees.load(),
                 double(g_allocs.img_alloc_bytes.load()) / 1048576.0,
                 double(g_allocs.img_free_bytes.load()) / 1048576.0,
                 double(g_allocs.img_live_bytes.load()) / 1048576.0,
                 double(g_allocs.img_peak_bytes.load()) / 1048576.0);
    std::fprintf(fp, "    \"buffers\": {\"allocs\": %llu, \"frees\": %llu, \"alloc_mib\": %.2f, \"free_mib\": %.2f, \"live_mib\": %.2f, \"peak_mib\": %.2f},\n",
                 (unsigned long long)g_allocs.buf_allocs.load(),
                 (unsigned long long)g_allocs.buf_frees.load(),
                 double(g_allocs.buf_alloc_bytes.load()) / 1048576.0,
                 double(g_allocs.buf_free_bytes.load()) / 1048576.0,
                 double(g_allocs.buf_live_bytes.load()) / 1048576.0,
                 double(g_allocs.buf_peak_bytes.load()) / 1048576.0);
    std::fprintf(fp, "    \"staging\": {\"requests\": %llu, \"bytes_mib\": %.2f},\n",
                 (unsigned long long)g_allocs.staging_requests.load(),
                 double(g_allocs.staging_bytes.load()) / 1048576.0);
    std::fprintf(fp, "    \"size_buckets\": {\"le4k\": %llu, \"le64k\": %llu, \"le1m\": %llu, \"le16m\": %llu, \"gt16m\": %llu},\n",
                 (unsigned long long)g_allocs.buckets[0].load(),
                 (unsigned long long)g_allocs.buckets[1].load(),
                 (unsigned long long)g_allocs.buckets[2].load(),
                 (unsigned long long)g_allocs.buckets[3].load(),
                 (unsigned long long)g_allocs.buckets[4].load());
    std::fprintf(fp, "    \"top_images\": [\n");
    for (size_t i = 0; i < emit_imgs; ++i) {
        const auto& im = top_imgs_copy[i];
        const double amp = im.guest_bytes ? (double(im.vram_bytes) / double(im.guest_bytes)) : 0.0;
        std::fprintf(fp, "      {\"w\": %u, \"h\": %u, \"vk_fmt\": %u, \"vram_mib\": %.2f, \"guest_mib\": %.2f, \"amp_ratio\": %.2f}%s\n",
                     im.w, im.h, im.fmt,
                     double(im.vram_bytes) / 1048576.0,
                     double(im.guest_bytes) / 1048576.0,
                     amp, (i + 1 < emit_imgs) ? "," : "");
    }
    std::fprintf(fp, "    ]\n  }\n");
    std::fprintf(fp, "}\n");
    std::fclose(fp);

    std::filesystem::rename(tmp_path, final_path, ec);
    if (ec) {
        std::filesystem::remove(final_path, ec);
        ec.clear();
        std::filesystem::rename(tmp_path, final_path, ec);
    }
    g_flushing.store(false);
}

} // namespace BbProf
