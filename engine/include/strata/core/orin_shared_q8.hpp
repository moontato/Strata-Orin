#pragma once

#include "strata/core/geometry.hpp"
#include <cstdint>

namespace strata::core {

// Caller owns the device allocation and keeps it alive until all sessions and graphs are quiescent.
struct OrinSharedQ8Backing { void* base; uint64_t bytes; };
// Exact native-smoke layout: for each QSA layer, K, V, K scales, V scales.
// Returns zero for a geometry other than Q4-Lite.
uint64_t orin_shared_q8_payload_bytes(const ModelGeometry& g);

}  // namespace strata::core
