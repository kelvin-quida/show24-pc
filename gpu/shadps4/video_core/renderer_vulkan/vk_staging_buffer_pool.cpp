// SPDX-FileCopyrightText: Copyright 2026 shadPS4 Emulator Project
// SPDX-License-Identifier: GPL-2.0-or-later

#include "bbport_prof_export.h"
#include "bbport_toggles.h"
#include <algorithm>
#include <bit>
#include <cstdio>
#include <cstdlib>
#include <cstring>

#include "common/alignment.h"
#include "common/assert.h"
#include "common/types.h"
#include "core/devtools/widget/gpu_memory.h"
#include "video_core/renderer_vulkan/vk_instance.h"
#include "video_core/renderer_vulkan/vk_scheduler.h"
#include "video_core/renderer_vulkan/vk_staging_buffer_pool.h"
#include "video_core/renderer_vulkan/vk_vram.h"

namespace Vulkan {

using VideoCore::MemoryType;

namespace {

// bbport: staging memory is populated (allocated and cleared) by the kernel on first CPU access,
// ~2 ms per 16 MiB block. Streaming bursts a few seconds apart re-created the blocks trimmed
// in between and copies into them ran at 0.3 GB/s (stutter). Blocks now live 30 s idle, the
// upload ring keeps BB_STAGING_KEEP_MB (512) and is populated at startup.
constexpr u64 RING_IDLE_FRAMES = 3000;
constexpr u64 LARGE_IDLE_FRAMES = 3000;
constexpr u64 PREWARM_BLOCKS = 8;
constexpr u64 LARGE_MIN_GRANULARITY = 64_KB;
constexpr u64 BLOCK_SIZE = StagingBufferPool::BlockSize();
constexpr size_t MAX_RING_BLOCKS_DEVICE = 8;  // 128 MiB max for DeviceLocal detiling scratch
constexpr size_t MAX_RING_BLOCKS_HOST = 16;   // 256 MiB max per host staging ring
constexpr size_t MAX_LARGE_CACHE_ENTRIES = 8;

u64 RoundAllocationSize(u64 size) {
    const u64 step = std::max(std::bit_floor(size) / 4, LARGE_MIN_GRANULARITY);
    return Common::AlignUp(size, step);
}

} // Anonymous namespace

StagingBufferPool::StagingBufferPool(const Instance& instance_, Scheduler& scheduler_)
    : instance{instance_}, scheduler{scheduler_} {
    const char* env = std::getenv("BB_STAGING_KEEP_MB");
    keep_blocks = std::min<u64>((env ? std::strtoull(env, nullptr, 10) : 128) * 1_MB / BLOCK_SIZE,
                                MAX_RING_BLOCKS_HOST);
    Ring& ring = rings[u32(MemoryType::HostUncached)];
    for (u64 i = 0; i < PREWARM_BLOCKS; ++i) {
        auto candidate = std::make_unique<VideoCore::StreamBuffer>(
            instance, scheduler, MemoryType::HostUncached, BLOCK_SIZE, /*allow_fail=*/(i > 0));
        if (!candidate->IsValid()) {
            std::fprintf(stderr,
                         "StagingBufferPool: prewarm stopped at %llu/%llu blocks due to OOM\n",
                         static_cast<unsigned long long>(i),
                         static_cast<unsigned long long>(PREWARM_BLOCKS));
            std::fflush(stderr);
            break;
        }
        auto& block = ring.blocks.emplace_back(Block{
            .buffer = std::move(candidate),
            .last_used_frame = frame,
        });
        if (!block.buffer->mapped_data.empty()) {
            std::memset(block.buffer->mapped_data.data(), 0, block.buffer->mapped_data.size());
        }
    }
}

StagingBufferPool::~StagingBufferPool() = default;

StagingBufferRef StagingBufferPool::Request(u64 size, MemoryType type, u64 alignment,
                                            bool deferred) {
    BbProf::RecordStagingAlloc(size);
    Ring& ring = rings[u32(type)];
    if (deferred || size > BLOCK_SIZE) {
        return *RequestLarge(size, type, deferred, /*allow_fail=*/false);
    }
    return RequestFromRing(ring, size, alignment, type);
}

std::optional<StagingBufferRef> StagingBufferPool::TryRequest(u64 size, MemoryType type,
                                                              u64 alignment, bool deferred) {
    BbProf::RecordStagingAlloc(size);
    Ring& ring = rings[u32(type)];
    if (deferred || size > BLOCK_SIZE) {
        return RequestLarge(size, type, deferred, /*allow_fail=*/true);
    }
    return RequestFromRing(ring, size, alignment, type);
}

StagingBufferRef StagingBufferPool::RequestFromRing(Ring& ring, u64 size, u64 alignment,
                                                    MemoryType type) {
    Block* best{};
    u64 best_offset{};
    for (size_t i = 0; i < ring.blocks.size(); ++i) {
        const size_t index = (ring.current + i) % ring.blocks.size();
        Block* block = &ring.blocks[index];
        if (const auto offset = block->buffer->Reserve(size, alignment, false)) {
            ring.current = index;
            best = block;
            best_offset = *offset;
            break;
        }
    }

    if (!best) {
        const size_t max_blocks =
            (type == MemoryType::DeviceLocal) ? MAX_RING_BLOCKS_DEVICE : MAX_RING_BLOCKS_HOST;
        if (ring.blocks.size() < max_blocks) {
            auto candidate = std::make_unique<VideoCore::StreamBuffer>(
                instance, scheduler, type, BLOCK_SIZE, /*allow_fail=*/true);
            if (!candidate->IsValid()) {
                ReclaimIdle(type);
                candidate = std::make_unique<VideoCore::StreamBuffer>(
                    instance, scheduler, type, BLOCK_SIZE,
                    /*allow_fail=*/!ring.blocks.empty());
            }
            if (candidate && candidate->IsValid()) {
                best = &ring.blocks.emplace_back(Block{
                    .buffer = std::move(candidate),
                    .last_used_frame = frame,
                });
                ring.current = ring.blocks.size() - 1;
                best_offset = *best->buffer->Reserve(size, alignment, false);
            } else {
                static constexpr std::array<const char*, NUM_TYPES> type_names = {
                    "DeviceLocal", "HostUncached", "HostCached"};
                const char* tname =
                    u32(type) < NUM_TYPES ? type_names[u32(type)] : "Unknown";
                std::fprintf(stderr,
                             "StagingBufferPool: %s 16 MiB block alloc failed; waiting on "
                             "oldest of %zu existing block(s)\n",
                             tname, ring.blocks.size());
                std::fflush(stderr);
            }
        }
        if (!best) {
            size_t oldest_idx = 0;
            u64 oldest_tick = ring.blocks[0].buffer->LastTick();
            for (size_t i = 1; i < ring.blocks.size(); ++i) {
                const u64 t = ring.blocks[i].buffer->LastTick();
                if (t < oldest_tick) {
                    oldest_tick = t;
                    oldest_idx = i;
                }
            }
            best = &ring.blocks[oldest_idx];
            ring.current = oldest_idx;
            best_offset = *best->buffer->Reserve(size, alignment, true);
        }
    }

    auto& buffer = *best->buffer;
    best->last_used_frame = frame;

    StagingBufferRef ref{
        .buffer = &buffer,
        .offset = best_offset,
        .size = size,
        .type = type,
    };
    if (!buffer.mapped_data.empty()) {
        ref.mapped = buffer.mapped_data.data() + best_offset;
    }
    return ref;
}

std::optional<StagingBufferRef> StagingBufferPool::RequestLarge(u64 size, MemoryType type,
                                                                bool deferred, bool allow_fail) {
    auto& cache = large_caches[u32(type)];
    const u64 max_size = std::max(size + size / 4, RoundAllocationSize(size));

    LargeBuffer* best{};
    LargeBuffer* in_flight{};
    for (LargeBuffer& entry : cache) {
        const u64 entry_size = entry.buffer->SizeBytes();
        if (entry.held || entry_size < size || entry_size > max_size) {
            continue;
        }
        if (!scheduler.IsFree(entry.tick)) {
            if (!in_flight || entry_size < in_flight->buffer->SizeBytes() ||
                (entry_size == in_flight->buffer->SizeBytes() && entry.tick < in_flight->tick)) {
                in_flight = &entry;
            }
            continue;
        }
        if (!best || entry_size < best->buffer->SizeBytes()) {
            best = &entry;
        }
    }

    if (!best && in_flight &&
        (type == MemoryType::DeviceLocal || cache.size() >= MAX_LARGE_CACHE_ENTRIES)) {
        scheduler.Wait(in_flight->tick);
        best = in_flight;
    }

    if (!best) {
        if (cache.size() >= MAX_LARGE_CACHE_ENTRIES) {
            std::erase_if(cache, [this](const LargeBuffer& entry) {
                return !entry.held && scheduler.IsFree(entry.tick);
            });
        }
        const u64 alloc_size = RoundAllocationSize(size);
        auto candidate = std::make_unique<VideoCore::Buffer>(
            instance, 0, alloc_size, type, "StagingBufferPool:Dedicated", /*allow_fail=*/true);
        if (!candidate->IsValid()) {
            ReclaimIdle(std::nullopt);
            in_flight = nullptr;
            for (LargeBuffer& entry : cache) {
                const u64 entry_size = entry.buffer->SizeBytes();
                if (entry.held || entry_size < size || entry_size > max_size) {
                    continue;
                }
                if (scheduler.IsFree(entry.tick)) {
                    if (!best || entry_size < best->buffer->SizeBytes()) {
                        best = &entry;
                    }
                    continue;
                }
                if (!in_flight || entry_size < in_flight->buffer->SizeBytes() ||
                    (entry_size == in_flight->buffer->SizeBytes() &&
                     entry.tick < in_flight->tick)) {
                    in_flight = &entry;
                }
            }
            if (!best && in_flight) {
                scheduler.Wait(in_flight->tick);
                best = in_flight;
            }
            if (!best) {
                candidate = std::make_unique<VideoCore::Buffer>(
                    instance, 0, alloc_size, type, "StagingBufferPool:Dedicated", allow_fail);
                if (allow_fail && !candidate->IsValid()) {
                    return std::nullopt;
                }
            }
        }
        if (!best && candidate && candidate->IsValid()) {
            best = &cache.emplace_back(LargeBuffer{
                .buffer = std::move(candidate),
                .tick = 0,
                .last_used_frame = frame,
                .held = false,
            });
        }
    }

    best->tick = scheduler.CurrentTick();
    best->last_used_frame = frame;
    best->held = deferred;

    VideoCore::Buffer& buffer = *best->buffer;
    StagingBufferRef ref{
        .buffer = &buffer,
        .offset = 0,
        .size = size,
        .type = type,
    };
    if (!buffer.mapped_data.empty()) {
        ref.mapped = buffer.mapped_data.data();
    }
    return ref;
}

void StagingBufferPool::FreeDeferred(const StagingBufferRef& ref) {
    auto& cache = large_caches[u32(ref.type)];
    const auto it = std::ranges::find_if(
        cache, [&](const LargeBuffer& entry) { return entry.buffer.get() == ref.buffer; });
    ASSERT_MSG(it != cache.end() && it->held, "FreeDeferred on an allocation that is not held");
    it->held = false;
    it->tick = scheduler.CurrentTick();
    it->last_used_frame = frame;
}

void StagingBufferPool::TickFrame() {
    ++frame;
    // bbport: only keep the warm upload ring (HostUncached) above 1 block long-term;
    // readback (HostCached) and detiling scratch (DeviceLocal) trim idle blocks after ~4 s.
    for (size_t i = 0; i < rings.size(); ++i) {
        TrimRing(rings[i], i != u32(MemoryType::HostUncached));
    }
    for (size_t i = 0; i < large_caches.size(); ++i) {
        TrimLarge(large_caches[i], i != u32(MemoryType::HostUncached));
    }
    PublishStats();
}

void StagingBufferPool::ReclaimIdle(std::optional<MemoryType> preserve_ring) {
    for (auto& cache : large_caches) {
        std::erase_if(cache, [this](const LargeBuffer& entry) {
            return !entry.held && scheduler.IsFree(entry.tick);
        });
    }
    for (size_t i = 0; i < rings.size(); ++i) {
        if (preserve_ring && i == u32(*preserve_ring)) {
            continue;
        }
        Ring& ring = rings[i];
        auto& blocks = ring.blocks;
        for (size_t j = blocks.size(); j-- > 0;) {
            if (!scheduler.IsFree(blocks[j].buffer->LastTick())) {
                continue;
            }
            blocks.erase(blocks.begin() + j);
            if (j < ring.current) {
                --ring.current;
            } else if (j == ring.current) {
                ring.current = 0;
            }
        }
        if (ring.current >= blocks.size()) {
            ring.current = 0;
        }
    }
}

void StagingBufferPool::TrimRing(Ring& ring, bool eager) {
    auto& blocks = ring.blocks;
    for (size_t i = blocks.size(); i-- > 0;) {
        const Block& block = blocks[i];
        if (blocks.size() <= (eager ? 1 : keep_blocks) ||
            frame - block.last_used_frame < (eager ? 240 : RING_IDLE_FRAMES) ||
            !scheduler.IsFree(block.buffer->LastTick())) {
            continue;
        }
        blocks.erase(blocks.begin() + i);
        if (i < ring.current) {
            --ring.current;
        } else if (i == ring.current) {
            ring.current = 0;
        }
    }
    if (ring.current >= blocks.size()) {
        ring.current = 0;
    }
}

void StagingBufferPool::TrimLarge(std::vector<LargeBuffer>& cache, bool eager) {
    std::erase_if(cache, [this, eager](const LargeBuffer& entry) {
        return !entry.held && frame - entry.last_used_frame >= (eager ? 240 : LARGE_IDLE_FRAMES) &&
               scheduler.IsFree(entry.tick);
    });
}

void StagingBufferPool::PublishStats() const {
    using namespace Core::Devtools::Widget;
    if (!GpuMemoryViewer::IsEnabled()) {
        return;
    }
    static constexpr std::array<const char*, NUM_TYPES> names = {"DeviceLocal", "HostUncached",
                                                                 "HostCached"};
    GpuMemoryGroup group{.name = "Staging"};
    for (size_t i = 0; i < NUM_TYPES; ++i) {
        u64 bytes = 0;
        for (const Block& block : rings[i].blocks) {
            bytes += block.buffer->SizeBytes();
        }
        for (const LargeBuffer& entry : large_caches[i]) {
            bytes += entry.buffer->SizeBytes();
        }
        if (bytes != 0) {
            group.rows.push_back({.name = names[i], .bytes = bytes});
        }
    }
    GpuMemoryViewer::Publish(std::move(group));
}

} // namespace Vulkan
