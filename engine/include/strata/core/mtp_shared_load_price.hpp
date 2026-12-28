// Price only the allocations in a weight-sharing MTP load. Bind, residual windows,
// sampler/q buffers and graph captures have separate accounting windows.
#pragma once
#include <cstdint>
#include <initializer_list>
#include <limits>

namespace strata::core {
struct MtpSharedLoadPrice {
    uint64_t state = 0;          // qsa_state_bytes: private KV and indexer arena
    uint64_t arena = 0;          // the same Bump::used that load() allocates
    uint64_t staging = 0;        // page-rounded mapped host allocations, including QSA staging
    uint64_t temporary = 0;      // peak host identity-vector allocation during load
    // The Orin SM87 shared-load window exceeded its arena/staging price by about 27 MiB per
    // additional owner. Include a bounded driver/allocator margin; the observed drop does not
    // identify how much is rounding, stream/event overhead, or other device-side accounting.
    uint64_t margin = 32ull << 20;

    static uint64_t sum(std::initializer_list<uint64_t> values) {
        uint64_t result = 0;
        for (uint64_t n : values) {
            if (n > std::numeric_limits<uint64_t>::max() - result)
                return std::numeric_limits<uint64_t>::max();
            result += n;
        }
        return result;
    }
    static uint64_t host_staging(uint64_t t, uint64_t heads, uint64_t step_bytes, bool force, bool floor) {
        auto round = [](uint64_t n) { return (n + 65535ull) & ~65535ull; };
        const uint64_t r2 = 2 * t;
        return sum({round(step_bytes + sizeof(int32_t)), round(heads * sizeof(int32_t)),
                    round(t * 4 + 64), round(r2 * 4 * 4 + 64), round(r2 * heads * 4 + 64),
                    round(64), round(t * 4 + 64), round(t * 4 + 64),
                    force ? round(64) : 0, floor ? round(64) : 0});
    }
    uint64_t persistent() const { return sum({state, arena, staging, margin}); }
    uint64_t total() const { return sum({persistent(), temporary}); }
};
} // namespace strata::core
