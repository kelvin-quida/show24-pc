// SPDX-License-Identifier: GPL-2.0-or-later

#include <algorithm>
#include <cstdlib>

#include "bbport_prof_export.h"
#include "video_core/renderer_vulkan/vk_gpu_profiler.h"
#include "video_core/renderer_vulkan/vk_instance.h"
#include "video_core/renderer_vulkan/vk_scheduler.h"

namespace Vulkan {

void GpuProfiler::Init(const Instance& instance, Scheduler& scheduler) {
    const char* env = std::getenv("BB_GPU_PROFILE");
    if (!env || env[0] != '1' || instance_ptr) {
        return;
    }
    instance_ptr = new GpuProfiler(instance, scheduler);
}

GpuProfiler::GpuProfiler(const Instance& instance, Scheduler& scheduler_)
    : device{instance.GetDevice()}, scheduler{scheduler_} {
    const vk::QueryPoolCreateInfo info = {
        .queryType = vk::QueryType::eTimestamp,
        .queryCount = NumSlices * SliceQueries,
    };
    pool = Check<"create timestamp query pool">(device.createQueryPoolUnique(info));
    device.resetQueryPool(*pool, 0, NumSlices * SliceQueries);
    period_ns = instance.GetPhysicalDevice().getProperties().limits.timestampPeriod;
    for (auto& k : keys) {
        k.reserve(SliceQueries);
    }
    std::printf("GPU profile: on (timestamp period %.2f ns)\n", period_ns);
    BbProf::SetGpuPassesJsonProvider([this] { return ExportJson(); });
}

void GpuProfiler::WriteTimestamp(u64 key) {
    if (used[slice] + 1 >= SliceQueries) {
        return; // the frame's slice is full: the rest of the frame goes to the last label
    }
    // Outside render passes: radv_CmdWriteTimestamp2 crashed inside some. Marks sit where a
    // pass, dispatch or submission ends anyway.
    scheduler.EndRendering();
    const u32 query = slice * SliceQueries + used[slice]++;
    keys[slice].push_back(key);
    current = key;
    scheduler.Record([pool = *pool, query](vk::CommandBuffer cmdbuf) {
        cmdbuf.writeTimestamp2(vk::PipelineStageFlagBits2::eAllCommands, pool, query);
    });
}

void GpuProfiler::BeginFrame() {
    // Close the frame: one more timestamp without a label.
    if (used[slice] > 0 && used[slice] < SliceQueries) {
        scheduler.EndRendering();
        const u32 query = slice * SliceQueries + used[slice]++;
        scheduler.Record([pool = *pool, query](vk::CommandBuffer cmdbuf) {
            cmdbuf.writeTimestamp2(vk::PipelineStageFlagBits2::eAllCommands, pool, query);
        });
        pending[slice] = true;
    }
    slice = (slice + 1) % NumSlices;
    // The oldest slice: its frame was submitted four frames ago.
    if (pending[slice]) {
        Collect(slice);
    }
    if (used[slice]) {
        device.resetQueryPool(*pool, slice * SliceQueries, used[slice]);
    }
    used[slice] = 0;
    keys[slice].clear();
    pending[slice] = false;
    Print();
}

void GpuProfiler::Collect(u32 which) {
    const u32 count = used[which];
    std::vector<u64> stamps(count);
    // Four frames on this is complete unless the GPU lags that far: then wait for it.
    const auto result = device.getQueryPoolResults(
        *pool, which * SliceQueries, count, count * sizeof(u64), stamps.data(), sizeof(u64),
        vk::QueryResultFlagBits::e64 | vk::QueryResultFlagBits::eWait);
    if (result != vk::Result::eSuccess) {
        return;
    }
    for (u32 i = 0; i + 1 < count; ++i) {
        const u64 key = keys[which][i];
        const double ns = double(stamps[i + 1] - stamps[i]) * period_ns;
        const double ms = ns / 1e6;
        auto& total = totals[key];
        total.ms += ms;
        ++total.segments;
        auto& cum = cumulative_totals[key];
        cum.ms += ms;
        ++cum.segments;
        if (idle_key == 0) {
            auto dit = described.find(key);
            if (dit != described.end() && dit->second.find("GPU idle") != std::string::npos) {
                idle_key = key;
            }
        }
        if (key == idle_key && idle_key != 0) {
            total_idle_ns.fetch_add(static_cast<u64>(ns), std::memory_order_relaxed);
        } else {
            total_active_ns.fetch_add(static_cast<u64>(ns), std::memory_order_relaxed);
        }
    }
    ++frames;
    ++cumulative_frames;
}

std::string GpuProfiler::ExportJson() const {
    if (cumulative_frames == 0) {
        return "{\"frames\": 0, \"total_ms_per_frame\": 0.0, \"passes\": []}";
    }
    std::vector<std::pair<u64, Total>> sorted(cumulative_totals.begin(), cumulative_totals.end());
    std::ranges::sort(sorted, [](const auto& a, const auto& b) { return a.second.ms > b.second.ms; });
    double sum = 0.0;
    for (const auto& [k, t] : sorted) {
        sum += t.ms;
    }
    std::string out;
    out.reserve(sorted.size() * 140 + 128);
    char hdr[192];
    std::snprintf(hdr, sizeof(hdr),
                  "{\"frames\": %llu, \"total_ms_per_frame\": %.3f, \"timestamp_period_ns\": %.3f, \"label_count\": %zu, \"passes\": [",
                  (unsigned long long)cumulative_frames, sum / double(cumulative_frames),
                  period_ns, sorted.size());
    out += hdr;
    const size_t emit = std::min<size_t>(sorted.size(), 128);
    for (size_t i = 0; i < emit; ++i) {
        const auto& [key, total] = sorted[i];
        auto dit = described.find(key);
        const std::string& label = (dit != described.end()) ? dit->second : std::string{};
        char row[256];
        std::snprintf(row, sizeof(row),
                      "{\"key\": \"0x%016llx\", \"ms_per_frame\": %.4f, \"total_ms\": %.3f, \"calls_per_frame\": %.2f, \"segments\": %llu, \"label\": \"",
                      (unsigned long long)key,
                      total.ms / double(cumulative_frames),
                      total.ms,
                      double(total.segments) / double(cumulative_frames),
                      (unsigned long long)total.segments);
        out += row;
        for (char ch : label) {
            if (ch == '"' || ch == '\\') { out += '\\'; out += ch; }
            else if (ch >= 0x20) out += ch;
        }
        out += (i + 1 < emit) ? "\"}," : "\"}";
    }
    out += "]}";
    return out;
}

void GpuProfiler::Print() {
    const auto now = std::chrono::steady_clock::now();
    if (now - window < std::chrono::seconds(5) || frames == 0) {
        return;
    }
    window = now;
    std::vector<std::pair<u64, Total>> sorted(totals.begin(), totals.end());
    std::ranges::sort(sorted, [](const auto& a, const auto& b) { return a.second.ms > b.second.ms; });
    double sum = 0;
    for (const auto& [key, total] : sorted) {
        sum += total.ms;
    }
    std::printf("GPU profile: %.2f ms/frame over %llu frames, %zu labels\n", sum / frames,
                static_cast<unsigned long long>(frames), sorted.size());
    for (size_t i = 0; i < std::min<size_t>(sorted.size(), 30); ++i) {
        const auto& [key, total] = sorted[i];
        std::printf("  %6.3f ms/frame %5.1f/frame  %s\n", total.ms / frames,
                    double(total.segments) / frames, described[key].c_str());
    }
    totals.clear();
    frames = 0;
}

} // namespace Vulkan
