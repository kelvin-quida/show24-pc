/* Minimal stubs for symbols referenced only by USVK_FSR4_VARIANT_AUTO and stage hooks. */
#include "usvk_capabilities.h"
#include "internal/usvk_stages.h"

UsVkStageHook usvkStageHook = NULL;

bool usvkQueryDeviceCapabilities(
    VkPhysicalDevice physicalDevice,
    UsVkGpuCapabilities *outCaps)
{
    (void)physicalDevice;
    (void)outCaps;
    return false;
}

void usvkProbeInstalledAssets(
    const UsVkAssetLoader *loader,
    UsVkInstalledAssets *outAssets)
{
    (void)loader;
    if (outAssets) {
        *outAssets = (UsVkInstalledAssets){0};
    }
}

UsVkFsr4Variant usvkSelectBestFsr4Variant(
    const UsVkGpuCapabilities *caps,
    const UsVkInstalledAssets *assets,
    bool *outFound)
{
    (void)caps;
    (void)assets;
    if (outFound) {
        *outFound = false;
    }
    return USVK_FSR4_VARIANT_AUTO;
}
