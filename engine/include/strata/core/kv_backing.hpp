// include/strata/core/kv_backing.hpp - what a session's K/V costs, in the units a memory decision needs.
//
// The engine already knows these numbers: `qsa_state_init` (src/core/layer.cpp) lays the pools out, the elastic
// pools reserve address space and map physical chunks, and `kv_block_bytes` (src/kernels/cuda/kv_stream.cu) is the
// size of one block of the host copy.  What was missing is the same arithmetic available BEFORE those calls, in
// the units a start decision needs: logical capacity (cells), virtual reservation (address space the elastic pools
// took), committed physical backing (the chunks mapped), resident device KV (the VRAM slots), the host copy
// (pinned, device-mapped), and the growth still ahead (the chunks a longer request will map).
//
// The four are not interchangeable and a budget that adds them is wrong.  An elastic pool at 262,144 cells
// reserves the address space for all of it and maps physical memory for `--kv-grow`'s first cells only; a streamed
// session keeps a window in VRAM and the authoritative copy in pinned host RAM, which on a board whose graphics
// memory IS RAM (a Jetson Orin, a DGX Spark) is the same memory the VRAM window came out of.
//
// Header-only and host-compilable: no CUDA, no device query, no allocation.  Nothing here transcribes a shape by
// hand - the shapes come from `QsaShapes` (kernels/qsa.hpp) and the widths from kv_q8.hpp / kv_q4.hpp, and
// `qsa_state_init` uses `kv_elastic_arrays` below for its own pools, so the layout and the estimate cannot drift.
#pragma once

#include <algorithm>
#include <cstdint>

#include "strata/kernels/kv_q4.hpp"      // kv_q4_bytes_per_head, the Q4_0 block
#include "strata/kernels/kv_q8.hpp"      // KV_Q8_GROUP, kv_q8_bytes_per_cell
#include "strata/kernels/kv_stream.hpp"  // the KvFormat codes: kKvF16 / kKvInt8 / kKvQ4 / kKvHybrid
#include "strata/kernels/qsa.hpp"        // QsaShapes

namespace strata::core {

/// The arrays of one K/V pool, in the order `qsa_state_init` assigns them, with the bytes each array uses per page
/// slot (one page = `page_size` cells of all KV heads).  THE LAYOUT AND THE ESTIMATE: src/core/layer.cpp builds its
/// elastic pools from this function, so an estimate made here is the layout the engine will actually build.
struct KvArrayBytes {
    int n = 0;
    uint64_t per[4] = {0, 0, 0, 0};
};

inline KvArrayBytes kv_elastic_arrays(const strata::kernels::QsaShapes& s, int fmt) {
    KvArrayBytes k;
    const uint64_t slot_rows = (uint64_t) s.n_head_kv * s.page_size;                       // rows in one page slot
    const uint64_t scale_row = (uint64_t) (s.head_dim / strata::kernels::KV_Q8_GROUP) * 2; // fp16 scale per 64 elements
    const uint64_t q4_row = strata::kernels::kv_q4_bytes_per_head((int) s.head_dim);
    if (fmt == strata::kernels::kKvHybrid) { k.n = 3; k.per[0] = slot_rows * s.head_dim; k.per[1] = slot_rows * scale_row; k.per[2] = slot_rows * q4_row; }
    else if (fmt == strata::kernels::kKvQ4) { k.n = 2; k.per[0] = slot_rows * q4_row; k.per[1] = slot_rows * q4_row; }
    else if (fmt == strata::kernels::kKvInt8) { k.n = 4; k.per[0] = slot_rows * s.head_dim; k.per[1] = slot_rows * s.head_dim; k.per[2] = slot_rows * scale_row; k.per[3] = slot_rows * scale_row; }
    else { k.n = 2; k.per[0] = slot_rows * s.head_dim * 2; k.per[1] = slot_rows * s.head_dim * 2; }   // F16
    return k;
}

/// One block of the host copy (KV streaming), per cell, all KV heads: the same expression `kv_block_bytes`
/// (src/kernels/cuda/kv_stream.cu) returns, kept here so a start can be priced before any kernel is built.
/// `kv_backing_test.cpp` compares the two for the four formats and several shapes.
inline uint64_t kv_host_block_bytes(const strata::kernels::QsaShapes& s, int fmt) {
    const uint64_t rows = (uint64_t) (s.n_head_kv * s.page_size);
    if (fmt == strata::kernels::kKvHybrid)
        return rows * (uint64_t) s.head_dim + rows * (uint64_t) (s.head_dim / strata::kernels::KV_Q8_GROUP) * 2 +
               rows * strata::kernels::kv_q4_bytes_per_head((int) s.head_dim);
    if (fmt == strata::kernels::kKvQ4) return rows * strata::kernels::kv_q4_bytes_per_head((int) s.head_dim) * 2;
    return fmt == strata::kernels::kKvInt8
               ? rows * (uint64_t) s.head_dim * 2 + rows * (uint64_t) (s.head_dim / strata::kernels::KV_Q8_GROUP) * 2 * 2
               : rows * (uint64_t) s.head_dim * 2 * 2;
}

/// The host copy of a streamed layer: one block per page plus the four runs' alignment slack (the `+ 4 * 256` of
/// `qsa_state_init`), and its total for `pages` pages.  Saturating: a page count that would wrap says so.
inline uint64_t kv_host_copy_bytes(const strata::kernels::QsaShapes& s, int64_t pages, int fmt, bool* wrapped = nullptr) {
    if (pages <= 0) return 0;
    const uint64_t block = kv_host_block_bytes(s, fmt);
    constexpr uint64_t kMax = ~uint64_t{0};
    if ((uint64_t) pages > (kMax - 4 * 256) / (block ? block : 1)) {
        if (wrapped) *wrapped = true;
        return kMax;
    }
    return (uint64_t) pages * block + 4 * 256;
}

/// Pages of `page_size` cells covering `max_cells` (the `pages` of `kv_plan`).
/// ceil(cells / page_size) without the addition ever wrapping: an absurd cell count is a signal to refuse, not a
/// request to produce a negative page count.
inline int64_t kv_div_ceil(int64_t cells, int64_t page_size) {
    if (cells <= 0 || page_size <= 0) return 0;
    return cells / page_size + (cells % page_size ? 1 : 0);
}

inline int64_t kv_pages_for(int64_t max_cells, int64_t page_size) {
    return kv_div_ceil(max_cells, page_size);
}

/// The page slots a streamed session keeps resident: the window `cells` rounded up to whole pages, and the whole
/// context when the window covers it (mode 0).  `resident_min` is `qsa_kv_resident_min()` - the least window the
/// engine will stream with.
inline int64_t kv_resident_pages_for(int64_t max_cells, int64_t window_cells, int64_t resident_min, int64_t page_size) {
    const int64_t pages = kv_pages_for(max_cells, page_size);
    if (window_cells <= 0 || pages <= 0) return pages;
    const int64_t r = kv_div_ceil(std::max<int64_t>(window_cells, resident_min), page_size);
    return r < pages ? r : pages;
}

inline uint64_t kv_round_up(uint64_t v, uint64_t gran) {
    if (gran == 0) return v;
    return (v + gran - 1) / gran * gran;
}

/// The address space one elastic pool reserves for `slots` page slots: each array starting on a chunk boundary,
/// each taking whole chunks (the `at` `qsa_state_init` hands to `VmmRange::reserve`).  Virtual: it is a plan of
/// addresses, not memory that exists.
inline uint64_t kv_elastic_reserve_bytes(const strata::kernels::QsaShapes& s, int64_t slots, int fmt, uint64_t gran,
                                         bool* wrapped = nullptr) {
    if (slots <= 0) return 0;
    const KvArrayBytes k = kv_elastic_arrays(s, fmt);
    constexpr uint64_t kMax = ~uint64_t{0};
    uint64_t at = 0;
    for (int i = 0; i < k.n; ++i) {
        if (k.per[i] && (uint64_t) slots > kMax / k.per[i]) { if (wrapped) *wrapped = true; return kMax; }
        const uint64_t bytes = (uint64_t) slots * k.per[i];
        const uint64_t rounded = kv_round_up(bytes, gran);
        if (at > kMax - rounded) { if (wrapped) *wrapped = true; return kMax; }
        at += rounded;
    }
    return at;
}

/// The physical memory one elastic pool holds mapped for `cells` cells: whole granularity chunks per array, over
/// the page slots those cells need (`pool_chunks` / `pool_slots_mapped` of src/core/layer.cpp).  This is what the
/// driver has taken, as opposed to the address space the pool reserved.
inline uint64_t kv_elastic_mapped_bytes(const strata::kernels::QsaShapes& s, int64_t cells, int64_t n_slots,
                                        int fmt, uint64_t gran, bool* wrapped = nullptr) {
    if (cells <= 0 || n_slots <= 0) return 0;
    const int64_t slots = std::min<int64_t>(n_slots, std::max<int64_t>(kv_div_ceil(cells, s.page_size), 1));
    const KvArrayBytes k = kv_elastic_arrays(s, fmt);
    constexpr uint64_t kMax = ~uint64_t{0};
    uint64_t sum = 0;
    for (int i = 0; i < k.n; ++i) {
        if (!k.per[i]) continue;
        if ((uint64_t) slots > (kMax - gran) / k.per[i]) { if (wrapped) *wrapped = true; return kMax; }
        const uint64_t chunks = (uint64_t) (((uint64_t) slots * k.per[i] + gran - 1) / gran);
        if (chunks > kMax / gran) { if (wrapped) *wrapped = true; return kMax; }
        const uint64_t bytes = chunks * gran;
        if (sum > kMax - bytes) { if (wrapped) *wrapped = true; return kMax; }
        sum += bytes;
    }
    return sum;
}

/// The physical memory the pool still has to map to reach `max_cells` from `cells` mapped now: the growth a longer
/// request will cause, which is what a start must be able to survive.
inline uint64_t kv_elastic_growth_bytes(const strata::kernels::QsaShapes& s, int64_t cells_now, int64_t max_cells,
                                        int64_t n_slots, int fmt, uint64_t gran) {
    const uint64_t full = kv_elastic_mapped_bytes(s, max_cells, n_slots, fmt, gran);
    const uint64_t now = kv_elastic_mapped_bytes(s, cells_now, n_slots, fmt, gran);
    return full > now ? full - now : 0;
}

}  // namespace strata::core
