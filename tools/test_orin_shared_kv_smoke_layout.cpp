#include "orin_shared_kv_smoke_layout.hpp"

#include <array>
#include <cassert>
#include <cstdio>

using strata::orin_kv_smoke::kIoAlignment;
using strata::orin_kv_smoke::slot_layout;

constexpr size_t pages = 65536, steps = 4, layers = 10, layer_values = 512;
constexpr size_t values = layers * layer_values;
constexpr auto layout = slot_layout(pages, steps, values);
static_assert(layout.out_k == 303136 && layout.out_v == 313376 && layout.stride == 323616);
static_assert(layout.stride * 4 == 1294464);

int main() {
    const std::array<size_t, 8> offsets{layout.map, layout.step, layout.id, layout.k, layout.v,
                                         layout.out_k, layout.out_v, layout.stride};
    const std::array<size_t, 7> sizes{pages*4, steps*4, 4, values*4, values*4, values*2, values*2};
    constexpr size_t legacy_stride = (pages + steps + 1) * 4 + values * (2*4 + 2*2);
    constexpr size_t legacy_out_k = (pages + steps + 1) * 4 + 2*values*4;
    static_assert(legacy_stride == 323604 && legacy_out_k == 303124);
    for (size_t slot = 0; slot < 4; ++slot) {
        // The board fault is reproduced by the original slot-0/2 addresses,
        // even with a perfectly aligned CUDA allocation root.
        assert((slot * legacy_stride + legacy_out_k) % 8 == (slot % 2 ? 0 : 4));
        for (size_t i = 0; i < sizes.size(); ++i) {
            assert((slot * layout.stride + offsets[i]) % kIoAlignment == 0);
            assert(offsets[i] + sizes[i] <= offsets[i + 1]);
        }
        for (size_t out : {layout.out_k,layout.out_v}) {
            for (size_t layer = 0; layer < layers; ++layer) {
                for (size_t d = 0; d < layer_values; d += 4) {
                    assert((slot * layout.stride + out + (layer * layer_values + d) * 2) % 8 == 0);
                }
                assert((slot * layout.stride + out + layer * layer_values * 2) % kIoAlignment == 0);
            }
        }
    }
    // An odd page count still needs to round both the next region and the slot stride.
    constexpr auto odd = slot_layout(3, 4, 5);
    static_assert(odd.step == 16 && odd.id == 32 && odd.k == 48 && odd.out_v == 128 && odd.stride == 144);
    std::puts("Orin smoke I/O layout tests passed");
}
