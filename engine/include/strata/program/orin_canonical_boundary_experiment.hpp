#pragma once
#include <algorithm>
#include <cstdint>
#include <limits>

// Experimental prompt planning, used only when the serving adapter is compiled with
// STRATA_ORIN_CANONICAL_BOUNDARY_EXPERIMENT. Default builds do not include it.
namespace orin_boundary_experiment {
enum class Op { invalid, prefill, verify };
struct Plan { Op op; uint32_t end; };
inline Plan next(uint32_t pos, uint32_t length, uint32_t chunk, bool enabled) {
    if (!chunk || pos >= length) return {Op::invalid, pos};
    if (pos == length - 1) return {Op::verify, pos + 1};
    uint32_t end = pos + std::min(chunk, length - 1 - pos);
    if (!enabled) return {Op::prefill, end};
    const uint64_t boundary = (uint64_t(pos) / 4096 + 1) * 4096;
    const uint64_t tail = boundary - 2;
    if (uint64_t(pos) >= tail && uint64_t(pos) < boundary) return {Op::verify, pos + 1};
    if (tail < end) end = static_cast<uint32_t>(tail);
    return {Op::prefill, end};
}
}
