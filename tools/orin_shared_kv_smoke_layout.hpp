#pragma once

#include <cstddef>
#include <cstdint>

namespace strata::orin_kv_smoke {

// kv_gather_q8_kernel stores ushort4 vectors; the wide variant stores uint4.
// Align every suballocation AND each slot base, not just the cudaMalloc root.
inline constexpr std::size_t kIoAlignment = 16;

constexpr std::size_t align_io(std::size_t n) {
    return (n + kIoAlignment - 1) & ~(kIoAlignment - 1);
}

struct SlotIoLayout {
    std::size_t map, step, id, k, v, out_k, out_v, stride;
};

// Internal probe geometry only. Counts are compile-time constants from Q4-Lite.
constexpr SlotIoLayout slot_layout(std::size_t pages, std::size_t step_words, std::size_t values) {
    SlotIoLayout l{};
    l.step = align_io(pages * sizeof(int32_t));
    l.id = align_io(l.step + step_words * sizeof(int32_t));
    l.k = align_io(l.id + sizeof(int32_t));
    l.v = align_io(l.k + values * sizeof(float));
    l.out_k = align_io(l.v + values * sizeof(float));
    l.out_v = align_io(l.out_k + values * sizeof(uint16_t));
    l.stride = align_io(l.out_v + values * sizeof(uint16_t));
    return l;
}

} // namespace strata::orin_kv_smoke
