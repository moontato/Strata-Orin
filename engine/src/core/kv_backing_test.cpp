// src/core/kv_backing_test.cpp - the K/V sizing an admission decision prices (no GPU, no allocation).
//
// Two things are checked.  First, the arithmetic itself: pages, resident windows, the elastic pool's address space
// and mapped chunks, and the growth from the first cells to the whole context.  Second, parity: the reference
// lambdas below are src/kernels/cuda/kv_stream.cu's kv_block_bytes and src/core/layer.cpp's own per-array sizes as
// they were before src/core/kv_backing.hpp existed (tools/check_kv_backing_parity.py re-checks that layer.cpp now
// builds its elastic pools through kv_elastic_arrays, so the layout and this estimate are the same code).
#include "strata/core/kv_backing.hpp"
#include "strata/core/layout.hpp"
#include "strata/kernels/kv_q4.hpp"
#include "strata/kernels/kv_q8.hpp"
#include "strata/kernels/qsa.hpp"

#include <cstdint>
#include <cstdio>
#include <string>
#include <vector>

using namespace strata::core;
using strata::kernels::QsaShapes;

static int fails = 0;
#define CHECK(c) do { if (!(c)) { std::printf("FAIL line %d: %s\n", __LINE__, #c); ++fails; } } while (0)

// The engine's own block size, transcribed from src/kernels/cuda/kv_stream.cu (kv_block_bytes).
static uint64_t ref_block_bytes(const QsaShapes& s, int fmt) {
    using namespace strata::kernels;
    const uint64_t rows = (uint64_t) (s.n_head_kv * s.page_size);
    if (fmt == kKvHybrid)
        return rows * (uint64_t) s.head_dim + rows * (uint64_t) (s.head_dim / KV_Q8_GROUP) * 2 +
               rows * kv_q4_bytes_per_head((int) s.head_dim);
    if (fmt == kKvQ4) return rows * kv_q4_bytes_per_head((int) s.head_dim) * 2;
    return fmt == kKvInt8 ? rows * (uint64_t) s.head_dim * 2 + rows * (uint64_t) (s.head_dim / KV_Q8_GROUP) * 2 * 2
                          : rows * (uint64_t) s.head_dim * 2 * 2;
}

// src/core/layer.cpp's per-array sizes for an elastic pool, as they were written there before the header existed.
static std::vector<uint64_t> ref_elastic_per(const QsaShapes& s, bool hybrid, bool q4, bool int8) {
    const uint64_t slot_rows = (uint64_t) s.n_head_kv * s.page_size;
    const uint64_t scale_row = (uint64_t) (s.head_dim / strata::kernels::KV_Q8_GROUP) * 2;
    const uint64_t q4_row = strata::kernels::kv_q4_bytes_per_head((int) s.head_dim);
    if (hybrid) return {slot_rows * s.head_dim, slot_rows * scale_row, slot_rows * q4_row};
    if (q4) return {slot_rows * q4_row, slot_rows * q4_row};
    if (int8) return {slot_rows * s.head_dim, slot_rows * s.head_dim, slot_rows * scale_row, slot_rows * scale_row};
    return {slot_rows * s.head_dim * 2, slot_rows * s.head_dim * 2};
}

int main() {
    constexpr uint64_t GiB = 1ull << 30, MiB = 1ull << 20;
    using namespace strata::kernels;

    // ---- the shapes the engine is compiled for, and what one page of K/V costs ----
    const QsaShapes s = qsa_real_shapes();
    CHECK(s.n_head_kv == 2 && s.head_dim == 256 && s.page_size == 4);
    // A BLOCK is one page: page_size (4) cells of all KV heads.  INT8: K 2x4x256 + V 2x4x256 + scales 2x4x(256/64)x2
    // = 2,048 + 2,048 + 64 + 64 = 4,224 B, the figure kv_stream.hpp quotes, and 1,056 B a cell.
    CHECK(kv_host_block_bytes(s, kKvInt8) == 4224);                                          // per block
    CHECK(kv_host_block_bytes(s, kKvInt8) == kv_q8_bytes_per_cell(s) * s.page_size);        // upstream's own INT8 width
    CHECK(kv_host_block_bytes(s, kKvQ4) == kv_q4_bytes_per_cell(s) * s.page_size);          // and its Q4_0 width
    CHECK(kv_host_block_bytes(s, kKvInt8) / s.page_size == 1056);                           // 1,056 B a cell
    CHECK(kv_host_block_bytes(s, kKvF16) == 8192);                                          // 2,048 B a cell
    CHECK(kv_host_block_bytes(s, kKvHybrid) == 3264);                                      // K8V4: 816 B a cell
    CHECK(kv_host_block_bytes(s, kKvHybrid) < kv_host_block_bytes(s, kKvF16));
    CHECK(kv_host_block_bytes(s, kKvHybrid) > kv_host_block_bytes(s, kKvQ4));

    // parity with the engine's own function, for four KV formats x several shapes
    for (int fmt : {kKvF16, kKvInt8, kKvQ4, kKvHybrid}) {
        for (int64_t hd : {64, 128, 256, 512}) {
            for (int64_t nkv : {1, 2, 4, 8}) {
                for (int64_t ps : {1, 4, 8, 16}) {
                    QsaShapes t = s; t.head_dim = hd; t.n_head_kv = nkv; t.page_size = ps;
                    CHECK(kv_host_block_bytes(t, fmt) == ref_block_bytes(t, fmt));
                }
            }
        }
    }
    // parity with layer.cpp's own elastic sizes, for the four formats
    for (int fmt : {kKvF16, kKvInt8, kKvQ4, kKvHybrid}) {
        const KvArrayBytes k = kv_elastic_arrays(s, fmt);
        const std::vector<uint64_t> r = ref_elastic_per(s, fmt == kKvHybrid, fmt == kKvQ4, fmt == kKvInt8);
        CHECK((int) r.size() == k.n);
        for (size_t i = 0; i < r.size(); ++i) CHECK(r[i] == k.per[i]);
        uint64_t sum = 0; for (uint64_t b : r) sum += b;
        CHECK(sum == kv_host_block_bytes(s, fmt));   // the arrays are one block (one page), split up
    }

    // ---- pages and resident windows ----
    CHECK(kv_pages_for(262144, 4) == 65536);
    CHECK(kv_pages_for(1, 4) == 1);
    CHECK(kv_pages_for(5, 4) == 2);
    CHECK(kv_pages_for(0, 4) == 0);
    CHECK(kv_resident_pages_for(262144, 4096, 4096, 4) == 1024);          // a streamed session: a 1,024-page window
    CHECK(kv_resident_pages_for(2048, 4096, 4096, 4) == 512);             // the window covers the context: mode 0
    CHECK(kv_resident_pages_for(262144, 0, 4096, 4) == 65536);            // --kv-resident 0: all in VRAM
    CHECK(kv_resident_pages_for(262144, 1024, 4096, 4) == 1024);          // the engine's floor raises a small window

    // ---- the host copy of a streamed layer ----
    const uint64_t host_one = kv_host_copy_bytes(s, kv_pages_for(262144, s.page_size), kKvInt8);
    CHECK(host_one == 65536ull * 4224ull + 1024);                          // 264 MiB a layer at 262,144 cells
    CHECK(host_one > 263 * MiB && host_one < 265 * MiB);
    CHECK(kv_host_copy_bytes(s, 0, kKvInt8) == 0);
    bool wrapped = false;
    CHECK(kv_host_copy_bytes(s, (int64_t) ((~0ull) >> 1), kKvInt8, &wrapped) == ~0ull && wrapped);
    CHECK(kv_host_copy_bytes(s, 1000, kKvInt8) == 1000ull * 4224ull + 1024);

    // ---- the elastic pool: address space, mapped chunks, growth ----
    const uint64_t G = 2ull * MiB;                                        // vmm.hpp's granularity
    const int64_t pages = kv_pages_for(262144, s.page_size);
    const uint64_t reserve = kv_elastic_reserve_bytes(s, pages, kKvInt8, G);
    CHECK(reserve == 264 * MiB);   // 128 + 128 + 4 + 4 MiB, each array starting on a chunk boundary
    CHECK(kv_elastic_reserve_bytes(s, pages, kKvQ4, G) == 144 * MiB);   // 2 arrays x 72 MiB of Q4_0 codes
    CHECK(kv_elastic_reserve_bytes(s, pages, kKvF16, G) == 512 * MiB);
    CHECK(kv_elastic_reserve_bytes(s, pages, kKvHybrid, G) == 204 * MiB);
    const uint64_t at_init = kv_elastic_mapped_bytes(s, 16384, pages, kKvInt8, G);
    // 16,384 cells = 4,096 page slots: 8 MiB of K + 8 MiB of V, and each 256 KiB scale run rounded up to a 2 MiB chunk
    CHECK(at_init == 8 * MiB + 8 * MiB + 2 * MiB + 2 * MiB);
    CHECK(at_init < reserve);                                                         // mapped is not the reservation
    const uint64_t at_full = kv_elastic_mapped_bytes(s, 262144, pages, kKvInt8, G);
    CHECK(at_full == reserve);                                                        // the whole context: every chunk mapped
    const uint64_t growth = kv_elastic_growth_bytes(s, 16384, 262144, pages, kKvInt8, G);
    CHECK(growth == reserve - at_init);
    // ten QSA layers of q4_lite at 262,144 cells: the figure the Orin start is priced against
    CHECK(10ull * at_full > 2.5 * GiB && 10ull * at_full < 2.7 * GiB);
    CHECK(kv_elastic_mapped_bytes(s, 0, pages, kKvInt8, G) == 0);
    CHECK(kv_elastic_mapped_bytes(s, 262144, 0, kKvInt8, G) == 0);
    CHECK(kv_elastic_growth_bytes(s, 262144, 262144, pages, kKvInt8, G) == 0);       // nothing left to map
    wrapped = false;
    CHECK(kv_elastic_reserve_bytes(s, (int64_t) ((~0ull) >> 2), kKvInt8, G, &wrapped) == ~0ull && wrapped);
    wrapped = false;
    // mapped is bounded by min(n_slots, cells/page_size): it can only overflow when BOTH are absurd
    CHECK(kv_elastic_mapped_bytes(s, 262144, (int64_t) ((~0ull) >> 3), kKvInt8, G, &wrapped) == 264 * MiB && !wrapped);
    wrapped = false;
    CHECK(kv_elastic_mapped_bytes(s, (int64_t) ((~0ull) >> 1), (int64_t) ((~0ull) >> 1), kKvInt8, G, &wrapped) == ~0ull && wrapped);

    if (fails == 0) std::printf("kv_backing_test: all checks passed\n");
    return fails == 0 ? 0 : 1;
}
