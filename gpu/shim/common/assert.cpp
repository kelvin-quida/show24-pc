// bbport: GPU-side assertion failures stop the port with exit code 23.
#include <cstdio>
#include <cstdlib>
#include <stdexcept>
#include "bbport_toggles.h"
#include "common/assert.h"
#include "common/logging/log.h"

// A draw-preparation worker translates shaders and builds pipelines ahead of the GPU thread, from
// guest memory the game may already have reused. Where it armed a recovery point (the same one a
// faulting read uses), an assertion on such data only abandons the speculation; the GPU thread
// prepares the draw itself, from memory as it is when the draw executes.
static void abandon_speculation() {
    if (!runtime_fault_recover) {
        return;
    }
    sigjmp_buf* recover = runtime_fault_recover;
    runtime_fault_recover = nullptr;
    std::fputs("GPU assertion while preparing a draw ahead of the GPU thread: leaving the draw to the GPU thread\n",
               stderr);
#ifdef _WIN32
    bb_longjmp(*recover, 1);
#else
    siglongjmp(*recover, 1);
#endif
}

#if defined(BBGPU_BUILD_DLL) && defined(_WIN32)
extern "C" {
__declspec(dllimport) void* __stdcall GetCurrentProcess(void);
__declspec(dllimport) int __stdcall TerminateProcess(void* process, unsigned int exit_code);
}
#endif

static thread_local bool g_assert_msg_logged = false;
static thread_local char g_last_critical_msg[1024] = {};

void bbgpu_record_critical_log(const char* file, int line, const char* func, const char* msg) {
    std::snprintf(g_last_critical_msg, sizeof(g_last_critical_msg), "%s:%d %s: %s",
                  file ? file : "?", line, func ? func : "?", msg ? msg : "(null)");
}

static void write_assert_log(const char* msg) {
    char path[1024];
    const char* user_dir = std::getenv("BB_GPU_USER_DIR");
    if (user_dir && user_dir[0] != '\0') {
        std::snprintf(path, sizeof(path), "%s/../last_bbgpu_assert.txt", user_dir);
    } else {
        std::snprintf(path, sizeof(path), "last_bbgpu_assert.txt");
    }
    FILE* fp = std::fopen(path, "wb");
    if (fp) {
        std::fprintf(fp, "%s\n", (msg && msg[0]) ? msg : "GPU library assertion failed (no message)");
        std::fflush(fp);
        std::fclose(fp);
    }
}

void assert_fail_impl() {
    abandon_speculation();
    if (!g_assert_msg_logged) {
        write_assert_log(g_last_critical_msg[0] != '\0'
                             ? g_last_critical_msg
                             : "assert_fail_impl() / UNREACHABLE() triggered without message");
    }
    g_last_critical_msg[0] = '\0';
    g_assert_msg_logged = false;
    std::fflush(stdout);
    std::fputs("STOP: GPU library assertion failed (see GPU log above)\n", stderr);
    std::fflush(stderr);
#if defined(BBGPU_BUILD_DLL) && defined(_WIN32)
    TerminateProcess(GetCurrentProcess(), 23u);
#endif
    std::_Exit(23);
}

[[noreturn]] void unreachable_impl() {
    assert_fail_impl();
    throw std::runtime_error("Unreachable code");
}

void assert_fail_debug_msg(const char* msg) {
    g_assert_msg_logged = true;
    write_assert_log(msg);
    std::fprintf(stderr, "\n[BBGPU ASSERTION FAILED]\n%s\n", msg ? msg : "(null)");
    std::fflush(stderr);
    LOG_CRITICAL(Debug, "Assertion Failed!\n{}", msg);
    assert_fail_impl();
}
