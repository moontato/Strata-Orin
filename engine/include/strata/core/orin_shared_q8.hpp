#pragma once

#include "strata/core/geometry.hpp"
#include "strata/core/orin_shared_kv_pool.hpp"
#include <cstdint>

namespace strata::core {

// Caller owns the device allocation and keeps it alive until all sessions and graphs are quiescent.
struct OrinSharedQ8Backing { void* base; uint64_t bytes; };

// The cells the preallocated resident KV payload holds.  It is the pool's own number, so the arena the backend
// allocates and the ledger the serving lane hands out cannot drift apart: the session code that walks the payload
// one layer at a time (src/core/session.cpp) and the slot count the KV pools are built from (src/core/layer.cpp)
// both read this.
constexpr uint64_t kOrinSharedKvCells = OrinSharedKvPool::physical_cells;
static_assert(kOrinSharedKvCells == 1048576ull, "the Orin shared KV pool's physical cells");

// Bytes of resident INT8 K/V per cell for the Q4-Lite geometry, measured with the pool this lane shipped with:
// the 524,288-cell pool's payload was 5,536,481,280 bytes, which is 524,288 x 10,560 (docs/DETAILS.md, the four-
// slot start's "one preallocated resident INT8 payload" line).  The pool's size is what moves; the per-cell figure
// is what was measured, and the payload below is their product.
constexpr uint64_t kOrinSharedKvBytesPerCell = 10560ull;
constexpr uint64_t kOrinSharedQ8PayloadBytes = kOrinSharedKvCells * kOrinSharedKvBytesPerCell;
static_assert(524288ull * kOrinSharedKvBytesPerCell == 5536481280ull,
              "10,560 bytes per cell is the figure the 524,288-cell pool measured");

// Exact native-smoke layout: for each QSA layer, K, V, K scales, V scales.
// Returns zero for a geometry other than Q4-Lite.
uint64_t orin_shared_q8_payload_bytes(const ModelGeometry& g);

}  // namespace strata::core
