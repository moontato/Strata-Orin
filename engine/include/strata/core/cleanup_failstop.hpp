#pragma once

#include <cstdio>
#include <cstdlib>

namespace strata::core {
// Cleanup is no longer safe to continue: the resource may still be live.
[[noreturn]] inline void cleanup_failstop(const char* operation, unsigned long long resource, long long error) noexcept {
    std::fprintf(stderr, "strata: FATAL cleanup failure: %s resource=0x%llx error=%lld; terminating inference\n",
                 operation, resource, error);
    std::fflush(stderr);
    std::abort();
}
}
