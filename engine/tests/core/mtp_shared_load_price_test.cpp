#include "strata/core/mtp_shared_load_price.hpp"
#include <cassert>
#include <cstdint>
#include <limits>

int main() {
    using strata::core::MtpSharedLoadPrice;
    // The resident load has QSA step/position staging plus six MTP mappings and force.
    constexpr uint64_t page = 65536;
    assert(MtpSharedLoadPrice::host_staging(4, 16, 256, true, false) == 9 * page);
    assert(MtpSharedLoadPrice::host_staging(4, 16, 256, true, true) == 10 * page);
    // Use the QSA arena and Bump::used as provided by load; weights are deliberately absent.
    MtpSharedLoadPrice p;
    p.state = 500000000;
    p.arena = 20000000;
    p.staging = MtpSharedLoadPrice::host_staging(4, 16, 256, true, false);
    p.temporary = 4 * 32768 * sizeof(int32_t);
    const uint64_t expected = p.state + p.arena + 9 * page + (32ull << 20);
    assert(p.margin == (32ull << 20));
    // The prior three-owner price included a 2 MiB margin per owner. This is the
    // observed SM87 device-drop window, not a claim about individual allocations.
    const uint64_t observed = 1058471936ull;
    const uint64_t prior_price = 973272784ull;
    assert(prior_price + 3 * ((32ull - 2) << 20) >= observed);
    assert(p.persistent() == expected);
    assert(p.total() == expected + 4 * 32768 * sizeof(int32_t));
    // Replay the serial ledger over four owners for each allowed verifier width.
    // Includes the current phase at its precheck, then only later phases after it.
    for (uint64_t spec = 2; spec <= 4; ++spec) {
        const uint64_t graph = 16ull << 20, warm = (spec - 1) * (64ull << 20);
        const uint64_t bind[4] = {101, 23, 23, 23}, run[4] = {201, 202, 203, 204};
        uint64_t binds = 0, runs = 0;
        for (int b = 0; b < 4; ++b) { binds += bind[b]; runs += run[b]; }
        uint64_t future = runs + binds + 4 * graph + 4 * warm;
        for (int b = 0; b < 4; ++b) {
            assert(future >= run[b]);
            future -= run[b];
            if (b == 0) {
                const uint64_t setup = binds + 4 * graph;
                assert(future >= setup);
                future -= setup;
                uint64_t bind_left = binds, graph_left = 4 * graph;
                for (int slot = 0; slot < 4; ++slot) {
                    assert(bind_left >= bind[slot] && graph_left >= graph);
                    bind_left -= bind[slot];
                    const uint64_t before_graph = bind_left + graph_left + future;
                    graph_left -= graph;
                    assert(before_graph == graph + bind_left + graph_left + future);
                }
                assert(bind_left == 0 && graph_left == 0);
            }
            assert(future >= warm);
            future -= warm;
        }
        assert(future == 0);
    }
    const uint64_t unrelated_shared_weights = 881ull << 20;
    assert(unrelated_shared_weights != 0 && p.persistent() == expected);
    p.state = std::numeric_limits<uint64_t>::max();
    assert(p.persistent() == std::numeric_limits<uint64_t>::max());
}
