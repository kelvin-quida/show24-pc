// SPDX-License-Identifier: GPL-2.0-or-later
// C-ABI DLL bridge for hosting ChronoRixun/show24-pc's bbgpu inside an external
// Windows host process (mlb17-run.exe) without linking bbnet or FFmpeg/avplayer.
#ifdef BBGPU_BUILD_DLL

#include <algorithm>
#include <chrono>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <mutex>
#include <SDL3/SDL.h>

#ifdef _WIN32
#include <windows.h>
#endif

#include "bbport_prof_export.h"
#include "bbport_toggles.h"
#include "common/types.h"
#include "bbgpu_abi.h"

#ifdef _WIN32
#define BBGPU_EXPORT extern "C" __declspec(dllexport)
#else
#define BBGPU_EXPORT extern "C" __attribute__((visibility("default")))
#endif

// Defined in bbgpu.cpp under BBGPU_BUILD_DLL
namespace BbGpuBridgeInternal {
bool GetSymbolAt(unsigned index, const char** out_nid, const char** out_lib,
                 const char** out_mod, uintptr_t* out_addr);
void InvokeWindowClose();
} // namespace BbGpuBridgeInternal

namespace Vulkan {
void FlushPipelineCacheForExit();
} // namespace Vulkan

namespace {
BbGpuHostCallbacks g_host_cbs{};
bool g_has_cbs = false;
std::mutex g_pad_mutex;
SDL_Gamepad* g_pad = nullptr;
bool g_pad_sdl_init = false;

static uint8_t axis_to_u8(int16_t v) {
    const int x = (static_cast<int>(v) + 32768) >> 8;
    return static_cast<uint8_t>(std::clamp(x, 0, 255));
}

static uint8_t trig_to_u8(int16_t v) {
    const int x = static_cast<int>(v) >> 7;
    return static_cast<uint8_t>(std::clamp(x, 0, 255));
}
} // namespace

// Symbols expected by shadPS4 / bbport shims (previously resolved against bb-probe.exe)
#ifdef _WIN32
/* Non-volatile integer (rbx, rbp, rdi, rsi, r12-r15), rsp, rip (0-72),
 * xmm6-15 (80-239), mxcsr (240), x87 control word (244). */
__asm__(".text\n"
        ".globl bb_setjmp\n"
        ".def bb_setjmp; .scl 2; .type 32; .endef\n"
        "bb_setjmp:\n"
        "    mov %rbx,0(%rcx)\n    mov %rbp,8(%rcx)\n    mov %rdi,16(%rcx)\n    mov %rsi,24(%rcx)\n"
        "    mov %r12,32(%rcx)\n    mov %r13,40(%rcx)\n    mov %r14,48(%rcx)\n    mov %r15,56(%rcx)\n"
        "    lea 8(%rsp),%rdx\n    mov %rdx,64(%rcx)\n    mov (%rsp),%rdx\n    mov %rdx,72(%rcx)\n"
        "    movups %xmm6,80(%rcx)\n    movups %xmm7,96(%rcx)\n    movups %xmm8,112(%rcx)\n"
        "    movups %xmm9,128(%rcx)\n    movups %xmm10,144(%rcx)\n    movups %xmm11,160(%rcx)\n"
        "    movups %xmm12,176(%rcx)\n    movups %xmm13,192(%rcx)\n    movups %xmm14,208(%rcx)\n"
        "    movups %xmm15,224(%rcx)\n    stmxcsr 240(%rcx)\n    fnstcw 244(%rcx)\n"
        "    xor %eax,%eax\n    ret\n"
        ".globl bb_longjmp\n"
        ".def bb_longjmp; .scl 2; .type 32; .endef\n"
        "bb_longjmp:\n"
        "    mov %edx,%eax\n    test %eax,%eax\n    jnz 1f\n    mov $1,%eax\n"
        "1:  mov 0(%rcx),%rbx\n    mov 8(%rcx),%rbp\n    mov 16(%rcx),%rdi\n    mov 24(%rcx),%rsi\n"
        "    mov 32(%rcx),%r12\n    mov 40(%rcx),%r13\n    mov 48(%rcx),%r14\n    mov 56(%rcx),%r15\n"
        "    movups 80(%rcx),%xmm6\n    movups 96(%rcx),%xmm7\n    movups 112(%rcx),%xmm8\n"
        "    movups 128(%rcx),%xmm9\n    movups 144(%rcx),%xmm10\n    movups 160(%rcx),%xmm11\n"
        "    movups 176(%rcx),%xmm12\n    movups 192(%rcx),%xmm13\n    movups 208(%rcx),%xmm14\n"
        "    movups 224(%rcx),%xmm15\n    ldmxcsr 240(%rcx)\n    fldcw 244(%rcx)\n"
        "    mov 64(%rcx),%rsp\n    jmp *72(%rcx)\n");
#endif

extern "C" {
__thread sigjmp_buf* runtime_fault_recover = nullptr;
uint64_t runtime_disabled_optimizations = 0;

uint64_t runtime_wait_begin(void) {
    if (!BbProf::WaitStatsEnabled()) return 0;
    return static_cast<uint64_t>(
        std::chrono::duration_cast<std::chrono::nanoseconds>(
            std::chrono::steady_clock::now().time_since_epoch())
            .count());
}
void runtime_wait_end(const char* kind, uint64_t start) {
    if (!start || !BbProf::WaitStatsEnabled()) return;
    const uint64_t now = static_cast<uint64_t>(
        std::chrono::duration_cast<std::chrono::nanoseconds>(
            std::chrono::steady_clock::now().time_since_epoch())
            .count());
    if (now > start) {
        BbProf::RecordWait(kind, now - start);
    }
}

int runtime_memory_is_mapped(uintptr_t address, uint64_t size) {
    if (g_has_cbs && g_host_cbs.memory_is_mapped) {
        return g_host_cbs.memory_is_mapped(g_host_cbs.udata, address, size);
    }
    return 0;
}

uint64_t runtime_memory_clamp(uintptr_t address, uint64_t size) {
    if (g_has_cbs && g_host_cbs.memory_clamp) {
        return g_host_cbs.memory_clamp(g_host_cbs.udata, address, size);
    }
    return 0;
}

int runtime_memory_region(uintptr_t address, uintptr_t* start, uintptr_t* end, int* mapped) {
    if (g_has_cbs && g_host_cbs.memory_region) {
        return g_host_cbs.memory_region(g_host_cbs.udata, address, start, end, mapped);
    }
    return 0;
}

int runtime_memory_write_backing(uintptr_t address, const void* data, uint64_t size) {
    if (g_has_cbs && g_host_cbs.memory_write_backing) {
        return g_host_cbs.memory_write_backing(g_host_cbs.udata, address, data, size);
    }
    return 0;
}

void runtime_memory_gpu_protect(uintptr_t address, uint64_t size, int read, int write) {
    if (g_has_cbs && g_host_cbs.memory_gpu_protect) {
        g_host_cbs.memory_gpu_protect(g_host_cbs.udata, address, size, read, write);
    }
}

void runtime_memory_set_gpu_hooks(BbGpuRangeHookFn map, BbGpuRangeHookFn unmap,
                                  BbGpuRangeHookFn invalidate) {
    if (g_has_cbs && g_host_cbs.memory_set_gpu_hooks) {
        g_host_cbs.memory_set_gpu_hooks(g_host_cbs.udata, map, unmap, invalidate);
    }
}

uint64_t runtime_process_time_us(void) {
    if (g_has_cbs && g_host_cbs.process_time_us) {
        return g_host_cbs.process_time_us(g_host_cbs.udata);
    }
    return static_cast<uint64_t>(
        std::chrono::duration_cast<std::chrono::microseconds>(
            std::chrono::steady_clock::now().time_since_epoch())
            .count());
}

uint64_t runtime_process_time_counter(void) {
    if (g_has_cbs && g_host_cbs.process_time_counter) {
        return g_host_cbs.process_time_counter(g_host_cbs.udata);
    }
    return runtime_process_time_us() * 1000ULL;
}

uint64_t runtime_tsc_frequency(void) {
    if (g_has_cbs && g_host_cbs.tsc_frequency) {
        return g_host_cbs.tsc_frequency(g_host_cbs.udata);
    }
    return 1000000000ULL;
}

int32_t* runtime_errno(void) {
    if (g_has_cbs && g_host_cbs.get_errno) {
        return g_host_cbs.get_errno(g_host_cbs.udata);
    }
    static thread_local int32_t tl_err = 0;
    return &tl_err;
}

int runtime_file_translate(const char* guest_path, char* host_out, size_t host_cap) {
    if (g_has_cbs && g_host_cbs.file_translate) {
        return g_host_cbs.file_translate(g_host_cbs.udata, guest_path, host_out,
                                         static_cast<uint64_t>(host_cap));
    }
    return 0;
}

void runtime_thread_attach_host(const char* name) {
    if (g_has_cbs && g_host_cbs.thread_attach_host) {
        g_host_cbs.thread_attach_host(g_host_cbs.udata, name);
    }
}

void runtime_restart(void) {
    if (g_has_cbs && g_host_cbs.restart) {
        g_host_cbs.restart(g_host_cbs.udata);
        return;
    }
    Vulkan::FlushPipelineCacheForExit();
    std::_Exit(0);
}

int runtime_savedata_wait_idle(unsigned timeout_ms) {
    if (g_has_cbs && g_host_cbs.savedata_wait_idle) {
        return g_host_cbs.savedata_wait_idle(g_host_cbs.udata, timeout_ms);
    }
    return 1;
}
} // extern "C"

namespace BbGpuBridgeInternal {
bool TryRecoverSpeculativeFault(void* ucontext) {
#ifdef _WIN32
    if (!runtime_fault_recover || !ucontext) return false;
    sigjmp_buf* rec = runtime_fault_recover;
    runtime_fault_recover = nullptr;
    auto* ep = static_cast<EXCEPTION_POINTERS*>(ucontext);
    if (!ep->ContextRecord) return false;
    ep->ContextRecord->Rip = static_cast<DWORD64>(reinterpret_cast<uintptr_t>(&bb_longjmp));
    ep->ContextRecord->Rcx = static_cast<DWORD64>(reinterpret_cast<uintptr_t>(rec));
    ep->ContextRecord->Rdx = 1;
    return true;
#else
    (void)ucontext;
    return false;
#endif
}

void InvokeWindowClose() {
    if (g_has_cbs && g_host_cbs.on_window_close) {
        g_host_cbs.on_window_close(g_host_cbs.udata);
    } else {
        std::_Exit(0);
    }
}
} // namespace BbGpuBridgeInternal

BBGPU_EXPORT void bbgpu_set_host_callbacks(const BbGpuHostCallbacks* cbs) {
    if (!cbs || cbs->struct_size == 0) {
        g_host_cbs = {};
        g_has_cbs = false;
        return;
    }
    BbGpuHostCallbacks copy{};
    const size_t n = std::min(static_cast<size_t>(cbs->struct_size), sizeof(BbGpuHostCallbacks));
    std::memcpy(&copy, cbs, n);
    g_host_cbs = copy;
    g_has_cbs = true;
}

BBGPU_EXPORT int bbgpu_get_symbol(unsigned index, const char** out_nid, const char** out_lib,
                                  const char** out_mod, uintptr_t* out_addr) {
    return BbGpuBridgeInternal::GetSymbolAt(index, out_nid, out_lib, out_mod, out_addr) ? 1 : 0;
}

BBGPU_EXPORT void bbgpu_flush_pipeline_cache(void) {
    Vulkan::FlushPipelineCacheForExit();
}

BBGPU_EXPORT void bbgpu_flush_profile(const char* out_dir) {
    BbProf::Flush(out_dir);
}

BBGPU_EXPORT void bbgpu_poll_pad_state(BbGpuPadState* out) {
    if (!out) return;
    out->buttons = 0u;
    out->lx = 128u;
    out->ly = 128u;
    out->rx = 128u;
    out->ry = 128u;
    out->l2 = 0u;
    out->r2 = 0u;
    out->pad_connected = 0u;
    out->reserved = 0u;

    std::scoped_lock lock{g_pad_mutex};
    if (!SDL_WasInit(SDL_INIT_VIDEO)) {
        return;
    }

    int numkeys = 0;
    const bool* keys = SDL_GetKeyboardState(&numkeys);
    if (keys && numkeys > 0) {
        auto key_down = [&](SDL_Scancode sc) { return static_cast<int>(sc) < numkeys && keys[sc]; };
        if (key_down(SDL_SCANCODE_RETURN) || key_down(SDL_SCANCODE_SPACE) || key_down(SDL_SCANCODE_Z)) {
            out->buttons |= 0x00004000u; // Cross
        }
        if (key_down(SDL_SCANCODE_BACKSPACE) || key_down(SDL_SCANCODE_X)) {
            out->buttons |= 0x00002000u; // Circle
        }
        if (key_down(SDL_SCANCODE_C)) out->buttons |= 0x00008000u; // Square
        if (key_down(SDL_SCANCODE_V)) out->buttons |= 0x00001000u; // Triangle
        if (key_down(SDL_SCANCODE_TAB) || key_down(SDL_SCANCODE_P)) {
            out->buttons |= 0x00000008u; // Options
        }
        if (key_down(SDL_SCANCODE_T)) out->buttons |= 0x00100000u; // Touchpad
        if (key_down(SDL_SCANCODE_UP))    out->buttons |= 0x00000010u; // D-Up
        if (key_down(SDL_SCANCODE_RIGHT)) out->buttons |= 0x00000020u; // D-Right
        if (key_down(SDL_SCANCODE_DOWN))  out->buttons |= 0x00000040u; // D-Down
        if (key_down(SDL_SCANCODE_LEFT))  out->buttons |= 0x00000080u; // D-Left
        if (key_down(SDL_SCANCODE_Q))     out->buttons |= 0x00000400u; // L1
        if (key_down(SDL_SCANCODE_E))     out->buttons |= 0x00000800u; // R1
        if (key_down(SDL_SCANCODE_1)) { out->buttons |= 0x00000100u; out->l2 = 255u; } // L2
        if (key_down(SDL_SCANCODE_3)) { out->buttons |= 0x00000200u; out->r2 = 255u; } // R2
        if (key_down(SDL_SCANCODE_W)) out->ly = 0u;
        if (key_down(SDL_SCANCODE_S)) out->ly = 255u;
        if (key_down(SDL_SCANCODE_A)) out->lx = 0u;
        if (key_down(SDL_SCANCODE_D)) out->lx = 255u;
    }

    if (!g_pad_sdl_init) {
        g_pad_sdl_init = SDL_WasInit(SDL_INIT_GAMEPAD) || SDL_InitSubSystem(SDL_INIT_GAMEPAD);
    }
    if (g_pad_sdl_init) {
        if (g_pad && !SDL_GamepadConnected(g_pad)) {
            SDL_CloseGamepad(g_pad);
            g_pad = nullptr;
        }
        if (!g_pad) {
            int count = 0;
            SDL_JoystickID* ids = SDL_GetGamepads(&count);
            if (ids && count > 0) {
                g_pad = SDL_OpenGamepad(ids[0]);
            }
            SDL_free(ids);
        }
        if (g_pad) {
            out->pad_connected = 1u;
            if (SDL_GetGamepadButton(g_pad, SDL_GAMEPAD_BUTTON_SOUTH))          out->buttons |= 0x00004000u;
            if (SDL_GetGamepadButton(g_pad, SDL_GAMEPAD_BUTTON_EAST))           out->buttons |= 0x00002000u;
            if (SDL_GetGamepadButton(g_pad, SDL_GAMEPAD_BUTTON_WEST))           out->buttons |= 0x00008000u;
            if (SDL_GetGamepadButton(g_pad, SDL_GAMEPAD_BUTTON_NORTH))          out->buttons |= 0x00001000u;
            if (SDL_GetGamepadButton(g_pad, SDL_GAMEPAD_BUTTON_START))          out->buttons |= 0x00000008u;
            if (SDL_GetGamepadButton(g_pad, SDL_GAMEPAD_BUTTON_DPAD_UP))        out->buttons |= 0x00000010u;
            if (SDL_GetGamepadButton(g_pad, SDL_GAMEPAD_BUTTON_DPAD_RIGHT))     out->buttons |= 0x00000020u;
            if (SDL_GetGamepadButton(g_pad, SDL_GAMEPAD_BUTTON_DPAD_DOWN))      out->buttons |= 0x00000040u;
            if (SDL_GetGamepadButton(g_pad, SDL_GAMEPAD_BUTTON_DPAD_LEFT))      out->buttons |= 0x00000080u;
            if (SDL_GetGamepadButton(g_pad, SDL_GAMEPAD_BUTTON_LEFT_SHOULDER))  out->buttons |= 0x00000400u;
            if (SDL_GetGamepadButton(g_pad, SDL_GAMEPAD_BUTTON_RIGHT_SHOULDER)) out->buttons |= 0x00000800u;
            if (SDL_GetGamepadButton(g_pad, SDL_GAMEPAD_BUTTON_LEFT_STICK))     out->buttons |= 0x00000002u;
            if (SDL_GetGamepadButton(g_pad, SDL_GAMEPAD_BUTTON_RIGHT_STICK))    out->buttons |= 0x00000004u;
            if (SDL_GetGamepadButton(g_pad, SDL_GAMEPAD_BUTTON_TOUCHPAD) || SDL_GetGamepadButton(g_pad, SDL_GAMEPAD_BUTTON_BACK)) out->buttons |= 0x00100000u;
            const uint8_t lx = axis_to_u8(SDL_GetGamepadAxis(g_pad, SDL_GAMEPAD_AXIS_LEFTX));
            const uint8_t ly = axis_to_u8(SDL_GetGamepadAxis(g_pad, SDL_GAMEPAD_AXIS_LEFTY));
            const uint8_t rx = axis_to_u8(SDL_GetGamepadAxis(g_pad, SDL_GAMEPAD_AXIS_RIGHTX));
            const uint8_t ry = axis_to_u8(SDL_GetGamepadAxis(g_pad, SDL_GAMEPAD_AXIS_RIGHTY));
            const uint8_t l2 = trig_to_u8(SDL_GetGamepadAxis(g_pad, SDL_GAMEPAD_AXIS_LEFT_TRIGGER));
            const uint8_t r2 = trig_to_u8(SDL_GetGamepadAxis(g_pad, SDL_GAMEPAD_AXIS_RIGHT_TRIGGER));
            if (std::abs(static_cast<int>(lx) - 128) > 10) out->lx = lx;
            if (std::abs(static_cast<int>(ly) - 128) > 10) out->ly = ly;
            if (std::abs(static_cast<int>(rx) - 128) > 10) out->rx = rx;
            if (std::abs(static_cast<int>(ry) - 128) > 10) out->ry = ry;
            if (l2 > out->l2) { out->l2 = l2; if (l2 > 40) out->buttons |= 0x00000100u; }
            if (r2 > out->r2) { out->r2 = r2; if (r2 > 40) out->buttons |= 0x00000200u; }
        }
    }
}

#endif // BBGPU_BUILD_DLL
