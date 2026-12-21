#pragma once

#include <algorithm>
#include <atomic>
#include <charconv>
#include <chrono>
#include <cstdlib>
#include <cstring>
#include <crt_externs.h>
#include <dispatch/dispatch.h>
#include <iterator>
#include <limits.h>
#include <mach-o/dyld.h>
#include <memory>
#include <mutex>
#include <string_view>
#include <unistd.h>

namespace q4m {

// local uses exec. Its launch PID, process name, command and loopback
// arguments must all still match. Never signal a process found by its port.
inline bool local_ane_process(const char* key) noexcept {
    const char* expected_pid = std::getenv(key);
    const char* local = std::getenv("LUNAMICA_LOCAL");
    if (!expected_pid || !local || std::strcmp(local, "1")) return false;
    char pid[32];
    const auto id = std::to_chars(std::begin(pid), std::end(pid), ::getpid());
    if (id.ec != std::errc{} || std::string_view(expected_pid) !=
        std::string_view(pid, size_t(id.ptr - pid))) return false;
    char path[PATH_MAX];
    uint32_t len = sizeof(path);
    if (_NSGetExecutablePath(path, &len)) return false;
    const auto* slash = std::strrchr(path, '/');
    if (std::strcmp(slash ? slash + 1 : path, "mometal")) return false;
    const int n = *_NSGetArgc();
    char** args = *_NSGetArgv();
    return n >= 9 && !std::strcmp(args[1], "serve") && !std::strcmp(args[3], "--model-name") &&
           !std::strcmp(args[4], "lunamica-qwen4") && !std::strcmp(args[n-4], "--host") &&
           !std::strcmp(args[n-3], "127.0.0.1") && !std::strcmp(args[n-2], "--port");
}

} // namespace q4m
