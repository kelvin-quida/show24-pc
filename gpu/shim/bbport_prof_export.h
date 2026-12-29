// SPDX-License-Identifier: GPL-2.0-or-later
// Observational profiling aggregator & JSON exporter for bbgpu.
// Zero hot-path overhead when env vars (BB_FRAME_STATS, BB_SHADER_PROFILE, BB_GPU_PROFILE,
// BB_WAIT_STATS, BB_PROFILE_DIR) are unset.
#pragma once

#include <array>
#include <atomic>
#include <cstdint>
#include <cstdlib>
#include <functional>
#include <string>
#include <vector>

namespace BbProf {

inline const char* ProfileDir() {
    static const char* dir = std::getenv("BB_PROFILE_DIR");
    return (dir && dir[0]) ? dir : nullptr;
}

inline bool Enabled() {
    static const bool on = [] {
        const char* p = std::getenv("BB_PROFILE_DIR");
        const char* f = std::getenv("BB_FRAME_STATS");
        const char* s = std::getenv("BB_SHADER_PROFILE");
        const char* g = std::getenv("BB_GPU_PROFILE");
        const char* w = std::getenv("BB_WAIT_STATS");
        return (p && p[0]) || (f && f[0] == '1') || (s && s[0] == '1') ||
               (g && g[0] == '1') || (w && w[0] == '1');
    }();
    return on;
}

inline bool ShaderProfileEnabled() {
    static const bool on = [] {
        const char* s = std::getenv("BB_SHADER_PROFILE");
        return s && s[0] == '1';
    }();
    return on;
}

inline bool WaitStatsEnabled() {
    static const bool on = [] {
        const char* w = std::getenv("BB_WAIT_STATS");
        return w && w[0] == '1';
    }();
    return on;
}

// Per-shader translation pass breakdown (filled on current thread by TranslateProgram).
struct LastTranslateStats {
    uint64_t decode_ns = 0;
    uint64_t cfg_ns = 0;
    uint64_t ir_translate_ns = 0;
    uint64_t opt_unstructured_ns = 0;
    uint64_t structurize_ns = 0;
    uint64_t opt_structured_ns = 0;
    uint32_t gcn_insns = 0;
    uint32_t gcn_bbs = 0;
    uint32_t ir_bbs_pre = 0;
    uint32_t ir_bbs_post = 0;
    uint32_t ir_insns = 0;
    bool valid = false;
};

LastTranslateStats& ThreadLastTranslate();

struct ShaderProfRecord {
    uint64_t pgm_hash = 0;
    uint32_t hw_stage = 0;
    uint32_t sw_stage = 0;
    uint32_t perm_idx = 0;
    uint32_t gcn_insns = 0;
    uint32_t gcn_bbs = 0;
    uint32_t ir_bbs_pre = 0;
    uint32_t ir_bbs_post = 0;
    uint32_t ir_insns = 0;
    uint32_t spirv_words = 0;
    uint32_t num_buffers = 0;
    uint32_t num_images = 0;
    uint32_t num_samplers = 0;
    uint8_t uses_shared_mem = 0;
    uint8_t uses_derivatives = 0;
    uint8_t uses_discard = 0;
    uint8_t on_worker = 0;
    uint64_t translate_ns = 0;
    uint64_t spirv_ns = 0;
    uint64_t vk_module_ns = 0;
};

void RecordShader(const ShaderProfRecord& rec, const LastTranslateStats& tr);
void RecordPipelineCreate(bool is_compute, bool on_worker, uint64_t ns);
void RecordPipelineCacheLookup(bool is_compute, bool hit);
void RecordShaderCacheLookup(bool hit);
void RecordFrameInterval(double frame_ms);
void RecordFaultBucket(uint32_t bucket, uint64_t us);
void RecordWait(const char* kind, uint64_t ns);
// hazard_bits: bit 0 = RAW, bit 1 = WAW, bit 2 = WAR, bit 3 = IMG
void RecordBarrierShader(uint64_t pgm_hash, bool is_compute, uint32_t hazard_bits);

// DMA & CPU<->GPU<->RAM sync counters
enum class BarrierSite : uint32_t {
    Draw = 0,
    Dispatch = 1,
    Indirect = 2,
    CopyBuf = 3,
    ImgXfer = 4,
    Submit = 5,
    Other = 6,
    Count = 7,
};

struct Counters {
    std::atomic<uint64_t> dma_copy_count{0}, dma_copy_bytes{0};
    std::atomic<uint64_t> dma_fill_count{0}, dma_fill_bytes{0};
    std::atomic<uint64_t> dma_gds_count{0}, dma_gds_bytes{0};
    std::atomic<uint64_t> dma_prefetch_count{0};
    std::atomic<uint64_t> copy_data_count{0};
    std::atomic<uint64_t> write_data_count{0}, write_data_bytes{0};
    std::atomic<uint64_t> download_buffer_count{0}, download_buffer_bytes{0};
    std::atomic<uint64_t> download_image_count{0}, download_image_bytes{0};
    std::atomic<uint64_t> eop_count{0}, eos_count{0};
    std::atomic<uint64_t> vk_queue_submits{0};
    std::atomic<uint64_t> vk_timeline_waits{0}, vk_timeline_wait_ns{0};
    std::atomic<uint64_t> vk_barriers_mem{0}, vk_barriers_img{0}, vk_barrier_flushes{0};
    std::atomic<uint64_t> vk_barrier_flushes_by_site[static_cast<size_t>(BarrierSite::Count)]{};
    std::atomic<uint64_t> vk_barrier_flushes_mem_write{0};
    std::atomic<uint64_t> vk_barrier_flushes_mem_war_only{0};
    std::atomic<uint64_t> vk_barrier_flushes_img_only{0};
    std::atomic<uint64_t> vk_barrier_raw_hits{0}, vk_barrier_waw_hits{0}, vk_barrier_war_hits{0};
    std::atomic<uint64_t> vk_barrier_waw_coalesced{0};
    std::atomic<uint64_t> vk_barrier_stream_skips{0};
    std::atomic<uint64_t> pm4_acquire_mem_count{0}, pm4_cs_flush_count{0};
    std::atomic<uint64_t> vk_copy_barriers{0};
    std::atomic<uint64_t> tex_evictions{0}, tex_eviction_writebacks{0};
    std::atomic<uint64_t> tex_registered_guest_bytes{0};
    std::atomic<uint64_t> tex_pressure_bytes{0}, tex_critical_bytes{0}, tex_total_used_bytes{0};
    std::atomic<uint64_t> sanitize_copy_layers_warns{0};
    // Cumulative shader pass totals (ns)
    std::atomic<uint64_t> sh_decode_ns{0}, sh_cfg_ns{0}, sh_ir_translate_ns{0};
    std::atomic<uint64_t> sh_opt_unstructured_ns{0}, sh_structurize_ns{0}, sh_opt_structured_ns{0};
    std::atomic<uint64_t> sh_spirv_emit_ns{0}, sh_vk_module_ns{0};
    std::atomic<uint64_t> sh_vk_gfx_pipe_ns{0}, sh_vk_cs_pipe_ns{0};
    std::atomic<uint64_t> sh_translated{0}, sh_worker_compiles{0}, sh_gpu_compiles{0};
    std::atomic<uint64_t> sh_gfx_pipes{0}, sh_cs_pipes{0};
    std::atomic<uint64_t> sh_cache_hits{0}, sh_cache_misses{0};
    std::atomic<uint64_t> pipe_gfx_hits{0}, pipe_gfx_misses{0};
    std::atomic<uint64_t> pipe_cs_hits{0}, pipe_cs_misses{0};
};

Counters& GetCounters();

// Provider hooks registered by Rasterizer / Instance / GpuProfiler for rich JSON snapshots.
using JsonProviderFn = std::function<std::string()>;
void SetGpuPassesJsonProvider(JsonProviderFn fn);
void SetDrawPipeJsonProvider(JsonProviderFn fn);
void SetDrawPhasesJsonProvider(JsonProviderFn fn);
void SetVramJsonProvider(JsonProviderFn fn);

// Periodically flush every 10s when BB_PROFILE_DIR is set.
void MaybePeriodicFlush();

// Write <dir>/bbgpu_profile.json atomically.
void Flush(const char* dir);

// --- GPU Pipeline Hardware Stats (VK_KHR_pipeline_executable_properties) ---
struct PipelineHwRecord {
    bool is_compute = false;
    uint64_t vs_hash = 0;
    uint64_t ps_or_cs_hash = 0;
    std::string stage_name;
    std::string exec_name;
    uint32_t subgroup_size = 0;
    uint32_t vgprs_used = 0, vgprs_avail = 0;
    uint32_t sgprs_used = 0, sgprs_avail = 0;
    uint32_t lds_bytes = 0, lds_avail = 0;
    uint32_t scratch_bytes = 0;
    uint32_t isa_bytes = 0;
    double theo_occupancy_pct = 0.0;
    std::vector<std::pair<std::string, double>> extra_stats;
};
void RecordPipelineHwStats(const PipelineHwRecord& rec);

// --- Per-Frame Critical Path Profiling ---
struct CriticalPathSnapshot {
    uint64_t drain_cycles = 0;
    uint64_t busy_cycles = 0;
    uint64_t bind_tex_cycles = 0;
    uint64_t bind_buf_cycles = 0;
    double cycles_per_us = 3890.0;
    double gpu_active_ms_total = 0.0;
    double gpu_idle_ms_total = 0.0;
};
using CriticalPathProviderFn = std::function<CriticalPathSnapshot()>;
void SetCriticalPathProvider(CriticalPathProviderFn fn);

// --- Internal Lock Profiling (wait time, contention, owner thread) ---
struct LockStat {
    const char* name = "";
    std::atomic<uint64_t> acquires{0};
    std::atomic<uint64_t> contentions{0};
    std::atomic<uint64_t> total_wait_ns{0};
    std::atomic<uint64_t> max_wait_ns{0};
    std::atomic<uint64_t> total_hold_ns{0};
    std::atomic<uint64_t> max_hold_ns{0};
    std::atomic<uint32_t> owner_tid{0};
    std::atomic<uint32_t> top_owner_tid{0};
    std::atomic<uint32_t> top_waiter_tid{0};
};
LockStat* RegisterLock(const char* name);
uint32_t CurrentTid() noexcept;
uint64_t SteadyNowNs() noexcept;

template <typename Mutex>
class ScopedLock {
public:
    ScopedLock(Mutex& m_, LockStat* stat_) noexcept : m(m_), stat(stat_) {
        if (!stat || !Enabled()) {
            m.lock();
            tracked = false;
            return;
        }
        tracked = true;
        stat->acquires.fetch_add(1, std::memory_order_relaxed);
        const uint32_t tid = CurrentTid();
        if (!m.try_lock()) {
            const uint32_t owner = stat->owner_tid.load(std::memory_order_acquire);
            const uint64_t t0 = SteadyNowNs();
            m.lock();
            const uint64_t wait_ns = SteadyNowNs() - t0;
            stat->contentions.fetch_add(1, std::memory_order_relaxed);
            stat->total_wait_ns.fetch_add(wait_ns, std::memory_order_relaxed);
            uint64_t cur_max = stat->max_wait_ns.load(std::memory_order_relaxed);
            while (wait_ns > cur_max &&
                   !stat->max_wait_ns.compare_exchange_weak(cur_max, wait_ns)) {
            }
            if (owner != 0) {
                stat->top_owner_tid.store(owner, std::memory_order_relaxed);
            }
            stat->top_waiter_tid.store(tid, std::memory_order_relaxed);
        }
        stat->owner_tid.store(tid, std::memory_order_release);
        hold_t0 = SteadyNowNs();
    }
    ~ScopedLock() noexcept {
        if (tracked) {
            const uint64_t hold_ns = SteadyNowNs() - hold_t0;
            stat->total_hold_ns.fetch_add(hold_ns, std::memory_order_relaxed);
            uint64_t cur_max = stat->max_hold_ns.load(std::memory_order_relaxed);
            while (hold_ns > cur_max &&
                   !stat->max_hold_ns.compare_exchange_weak(cur_max, hold_ns)) {
            }
            stat->owner_tid.store(0, std::memory_order_release);
        }
        m.unlock();
    }
    ScopedLock(const ScopedLock&) = delete;
    ScopedLock& operator=(const ScopedLock&) = delete;

private:
    Mutex& m;
    LockStat* stat;
    uint64_t hold_t0 = 0;
    bool tracked = false;
};

// --- GPU / VMA / Staging Allocation Profiling ---
void RecordGpuAlloc(bool is_image, uint64_t vram_bytes, uint64_t guest_bytes,
                    uint32_t w, uint32_t h, uint32_t fmt_u32);
void RecordGpuFree(bool is_image, uint64_t vram_bytes);
void RecordStagingAlloc(uint64_t bytes);

} // namespace BbProf
