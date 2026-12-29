// Ordinary direct verifier group bound. Host-only; no CUDA execution.
#include "strata/core/expert_source.hpp"
#include <cassert>
#include <cstdint>

int main() {
    using namespace strata::core;
    assert(ordinary_direct_group_cap(1, false, false, 1, 8, 8) == 8);
    assert(ordinary_direct_group_cap(1, false, false, 4, 8, 32) == 32);
    assert(ordinary_direct_group_cap(0, false, false, 4, 8, 32) == 0);
    assert(ordinary_direct_group_cap(2, false, false, 4, 8, 32) == 0);
    assert(ordinary_direct_group_cap(1, true, false, 4, 8, 32) == 0);
    assert(ordinary_direct_group_cap(1, false, true, 4, 8, 32) == 0);
    assert(ordinary_direct_group_cap(1, false, false, 4, 8, 24) == 24);
    assert(ordinary_direct_group_cap(1, false, false, 100, 8, 800) == 128);
    assert(ordinary_direct_group_cap(1, false, false, INT64_MAX, 8, 32) == 0);
    GpuPlanSink p{};
    p.pcie_mode = 1; p.staging_cap = 16; p.cap = 32;
    p.pcie_group_cap = ordinary_direct_group_cap(1, false, false, 4, 8, 32);
    assert(pcie_group_limit(p) == 32);
    p.pcie_group_cap = ordinary_direct_group_cap(1, false, true, 4, 8, 32);
    p.staging_cap = 8;
    assert(pcie_group_limit(p) == 8);
    return 0;
}
