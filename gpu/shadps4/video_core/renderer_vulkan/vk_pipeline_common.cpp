// SPDX-FileCopyrightText: Copyright 2024 shadPS4 Emulator Project
// SPDX-License-Identifier: GPL-2.0-or-later

#include <algorithm>
#include <cctype>
#include <span>

#include <boost/container/small_vector.hpp>
#include <boost/container/static_vector.hpp>

#include "bbport_prof_export.h"
#include "shader_recompiler/resource.h"
#include "video_core/renderer_vulkan/vk_instance.h"
#include "video_core/renderer_vulkan/vk_pipeline_cache.h"
#include "video_core/renderer_vulkan/vk_pipeline_common.h"
#include "video_core/renderer_vulkan/vk_scheduler.h"

namespace Vulkan {

Pipeline::Pipeline(const Instance& instance_, Scheduler& scheduler_, DescriptorHeap& desc_heap_,
                   const Shader::Profile& profile_, vk::PipelineCache pipeline_cache,
                   bool is_compute_ /*= false*/)
    : instance{instance_}, scheduler{scheduler_}, desc_heap{desc_heap_}, profile{profile_},
      is_compute{is_compute_} {}

Pipeline::~Pipeline() = default;


void Pipeline::BindResources(DescriptorWrites& set_writes,
                             const Shader::PushData& push_data) const {
    const auto bind_point =
        IsCompute() ? vk::PipelineBindPoint::eCompute : vk::PipelineBindPoint::eGraphics;
    const auto stage_flags = IsCompute() ? vk::ShaderStageFlagBits::eCompute : AllGraphicsStageBits;
    const vk::PipelineLayout layout = *pipeline_layout;
    scheduler.Record([layout, stage_flags, push_data](vk::CommandBuffer cmdbuf) {
        cmdbuf.pushConstants(layout, stage_flags, 0u, sizeof(push_data), &push_data);
    });

    // Bind descriptor set.
    if (set_writes.empty()) {
        return;
    }

    if (uses_push_descriptors) {
        if (!scheduler.IsRecordingDeferred()) {
            scheduler.Record([&](vk::CommandBuffer cmdbuf) {
                cmdbuf.pushDescriptorSetKHR(bind_point, layout, 0, set_writes);
            });
            return;
        }
        // Writes and the infos they point to are laid out in the recording chunk, with the
        // pointers already aimed at those copies: the command only carries a span.
        size_t bytes = set_writes.size() * sizeof(vk::WriteDescriptorSet) + 64;
        for (const auto& write : set_writes) {
            bytes += write.descriptorCount *
                         (sizeof(vk::DescriptorBufferInfo) + sizeof(vk::DescriptorImageInfo) +
                          sizeof(vk::BufferView)) +
                     32;
        }
        scheduler.ReserveRecordData(bytes);
        const auto writes = scheduler.RecordData(std::span<const vk::WriteDescriptorSet>{set_writes});
        auto* patched = const_cast<vk::WriteDescriptorSet*>(writes.data());
        for (size_t i = 0; i < writes.size(); ++i) {
            auto& write = patched[i];
            if (write.pBufferInfo) {
                write.pBufferInfo = scheduler.RecordData(std::span{write.pBufferInfo, write.descriptorCount}).data();
            }
            if (write.pImageInfo) {
                write.pImageInfo = scheduler.RecordData(std::span{write.pImageInfo, write.descriptorCount}).data();
            }
            if (write.pTexelBufferView) {
                write.pTexelBufferView =
                    scheduler.RecordData(std::span{write.pTexelBufferView, write.descriptorCount}).data();
            }
        }
        scheduler.Record([bind_point, layout, writes](vk::CommandBuffer cmdbuf) {
            cmdbuf.pushDescriptorSetKHR(bind_point, layout, 0, writes);
        });
        return;
    }

    // Descriptor set updates are device calls: they stay on this thread.
    const auto desc_set = desc_heap.Commit(*desc_layout);
    for (auto& set_write : set_writes) {
        set_write.dstSet = desc_set;
    }
    instance.GetDevice().updateDescriptorSets(set_writes, {});
    scheduler.Record([bind_point, layout, desc_set](vk::CommandBuffer cmdbuf) {
        cmdbuf.bindDescriptorSets(bind_point, layout, 0, desc_set, {});
    });
}

std::string Pipeline::GetDebugString() const {
    std::string stage_desc;
    for (const auto& stage : stages) {
        if (stage) {
            const auto shader_name = PipelineCache::GetShaderName(stage->hw_stage, stage->pgm_hash);
            if (stage_desc.empty()) {
                stage_desc = shader_name;
            } else {
                stage_desc = fmt::format("{},{}", stage_desc, shader_name);
            }
        }
    }
    return stage_desc;
}

void Pipeline::CollectPipelineExecutableHwStats(const Instance& instance, vk::Pipeline pipe,
                                                bool is_compute, u64 vs_hash, u64 ps_or_cs_hash) {
    if (!BbProf::Enabled() || !instance.IsPipelineExecutablePropertiesSupported() || !pipe) {
        return;
    }
    if (!VULKAN_HPP_DEFAULT_DISPATCHER.vkGetPipelineExecutablePropertiesKHR ||
        !VULKAN_HPP_DEFAULT_DISPATCHER.vkGetPipelineExecutableStatisticsKHR) {
        return;
    }
    const vk::Device device = instance.GetDevice();
    const vk::PipelineInfoKHR info{.pipeline = pipe};
    auto [res_p, props] = device.getPipelineExecutablePropertiesKHR(info);
    if (res_p != vk::Result::eSuccess) {
        return;
    }
    auto lower_str = [](std::string_view sv) {
        std::string s(sv);
        for (char& ch : s) {
            ch = static_cast<char>(std::tolower(static_cast<unsigned char>(ch)));
        }
        return s;
    };
    for (u32 i = 0; i < props.size(); ++i) {
        const auto& ep = props[i];
        const vk::PipelineExecutableInfoKHR ei{.pipeline = pipe, .executableIndex = i};
        auto [res_s, stats] = device.getPipelineExecutableStatisticsKHR(ei);
        if (res_s != vk::Result::eSuccess) {
            continue;
        }
        BbProf::PipelineHwRecord rec{};
        rec.is_compute = is_compute;
        rec.vs_hash = vs_hash;
        rec.ps_or_cs_hash = ps_or_cs_hash;
        rec.stage_name = vk::to_string(ep.stages);
        rec.exec_name = ep.name.data();
        rec.subgroup_size = ep.subgroupSize;
        for (const auto& st : stats) {
            const std::string lname = lower_str(st.name.data());
            double val = 0.0;
            switch (st.format) {
            case vk::PipelineExecutableStatisticFormatKHR::eBool32:
                val = st.value.b32 ? 1.0 : 0.0;
                break;
            case vk::PipelineExecutableStatisticFormatKHR::eInt64:
                val = static_cast<double>(st.value.i64);
                break;
            case vk::PipelineExecutableStatisticFormatKHR::eUint64:
                val = static_cast<double>(st.value.u64);
                break;
            case vk::PipelineExecutableStatisticFormatKHR::eFloat64:
                val = st.value.f64;
                break;
            }
            if (lname.find("vgpr") != std::string::npos) {
                if (lname.find("available") != std::string::npos ||
                    lname.find("physical") != std::string::npos) {
                    rec.vgprs_avail = static_cast<u32>(val);
                } else if (lname.find("used") != std::string::npos ||
                           lname.find("alloc") != std::string::npos ||
                           rec.vgprs_used == 0) {
                    rec.vgprs_used = static_cast<u32>(val);
                }
            } else if (lname.find("sgpr") != std::string::npos) {
                if (lname.find("available") != std::string::npos ||
                    lname.find("physical") != std::string::npos) {
                    rec.sgprs_avail = static_cast<u32>(val);
                } else if (lname.find("used") != std::string::npos ||
                           lname.find("alloc") != std::string::npos ||
                           rec.sgprs_used == 0) {
                    rec.sgprs_used = static_cast<u32>(val);
                }
            } else if (lname.find("lds") != std::string::npos ||
                       lname.find("local data share") != std::string::npos ||
                       lname.find("shared memory") != std::string::npos) {
                if (lname.find("used") != std::string::npos ||
                    lname.find("usage") != std::string::npos ||
                    lname.find("alloc") != std::string::npos ||
                    lname.find("workgroup") != std::string::npos) {
                    rec.lds_bytes = static_cast<u32>(val);
                } else {
                    // Driver reports total CU LDS capacity (e.g. "LDS Size" = 65536 on amdvlk64)
                    rec.lds_avail = static_cast<u32>(val);
                }
            } else if (lname.find("scratch") != std::string::npos) {
                rec.scratch_bytes = static_cast<u32>(val);
            } else if (lname.find("isa") != std::string::npos ||
                       lname.find("code size") != std::string::npos ||
                       lname.find("binary size") != std::string::npos ||
                       lname.find("instruction") != std::string::npos) {
                if (rec.isa_bytes == 0 && val > 0.0) {
                    rec.isa_bytes = static_cast<u32>(val);
                }
            }
            rec.extra_stats.emplace_back(st.name.data(), val);
        }
        static std::atomic<u32> stats_logged{0};
        if (BbProf::ShaderProfileEnabled() && !rec.extra_stats.empty() &&
            stats_logged.fetch_add(1, std::memory_order_relaxed) < 2) {
            std::printf("GPU HW stat names (%s):", rec.exec_name.c_str());
            for (const auto& [nm, v] : rec.extra_stats) {
                std::printf(" '%s'=%.0f", nm.c_str(), v);
            }
            std::printf("\n");
        }
        // RDNA2 theoretical occupancy estimate per SIMD32 (max 16 waves, 1024 VGPRs, 64 KiB LDS/CU).
        const u32 vgpr_total = rec.vgprs_avail ? rec.vgprs_avail : 1024u;
        const u32 lds_total = rec.lds_avail ? rec.lds_avail : 65536u;
        const u32 gran = (rec.subgroup_size == 64u) ? 16u : 8u;
        const u32 max_waves = 16u;
        u32 by_vgpr = max_waves;
        if (rec.vgprs_used > 0u) {
            const u32 aligned = ((rec.vgprs_used + gran - 1u) / gran) * gran;
            by_vgpr = std::clamp<u32>(vgpr_total / std::max<u32>(aligned, 1u), 1u, max_waves);
        }
        u32 by_lds = max_waves;
        if (rec.lds_bytes > 0u) {
            const u32 per_simd_lds = std::max<u32>(lds_total / 2u, 1u);
            by_lds = std::clamp<u32>(per_simd_lds / rec.lds_bytes, 1u, max_waves);
        }
        rec.theo_occupancy_pct = 100.0 * double(std::min(by_vgpr, by_lds)) / double(max_waves);
        BbProf::RecordPipelineHwStats(rec);
    }
}

} // namespace Vulkan
