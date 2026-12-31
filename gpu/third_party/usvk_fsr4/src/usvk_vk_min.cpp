/* Minimal Vulkan function-table loader for standalone usvk_fsr4. */
#define USVK_VK_NO_NAMES
#include "internal/usvk_vk.h"

#include <string>

namespace {
const UsVkFunctions &defaults = usvkLoaderFunctions;

template <class Get, class Handle>
PFN_vkVoidFunction find(Get get, Handle handle, const char *name)
{
    const PFN_vkVoidFunction fn = get(handle, name);
    return fn ? fn : get(handle, (std::string(name) + "KHR").c_str());
}
} // namespace

USVK_THREAD_LOCAL const UsVkFunctions *usvkVk = &usvkLoaderFunctions;

bool usvkVkLoad(UsVkFunctions *out, PFN_vkGetInstanceProcAddr getInstanceProcAddr, VkInstance instance,
    PFN_vkGetDeviceProcAddr getDeviceProcAddr, VkDevice device)
{
    UsVkFunctions &f = *out;
    f = defaults;
    if (getInstanceProcAddr) {
        if (!instance) return false;
        f.vkGetInstanceProcAddr = getInstanceProcAddr;
        f.vkCreateInstance = reinterpret_cast<PFN_vkCreateInstance>(getInstanceProcAddr(VK_NULL_HANDLE, "vkCreateInstance"));
#define USVK_VK_INSTANCE(name) f.name = reinterpret_cast<PFN_##name>(find(getInstanceProcAddr, instance, #name));
#include "internal/usvk_vk_functions.inc"
#undef USVK_VK_INSTANCE
        if (!getDeviceProcAddr) getDeviceProcAddr = f.vkGetDeviceProcAddr;
    }
    if (getDeviceProcAddr && device) {
        f.vkGetDeviceProcAddr = getDeviceProcAddr;
#define USVK_VK_DEVICE(name) f.name = reinterpret_cast<PFN_##name>(find(getDeviceProcAddr, device, #name));
#include "internal/usvk_vk_functions.inc"
#undef USVK_VK_DEVICE
    }
    bool complete = true;
#define USVK_VK_INSTANCE(name) complete = complete && f.name;
#include "internal/usvk_vk_functions.inc"
#undef USVK_VK_INSTANCE
    if (device) {
        if (!f.vkGetBufferDeviceAddress)
            f.vkGetBufferDeviceAddress = [](VkDevice, const VkBufferDeviceAddressInfo *) -> VkDeviceAddress { return 0; };
#define USVK_VK_DEVICE(name) complete = complete && f.name;
#include "internal/usvk_vk_functions.inc"
#undef USVK_VK_DEVICE
    }
    return complete;
}
