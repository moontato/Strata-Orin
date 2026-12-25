#!/usr/bin/env python3
"""Host check of the four-slot shared-binding contract (no CUDA, no device).

`verify_shared_binding` is what stops the probe from starting on a session set that
does not actually share one resident INT8 K/V payload. It is pure pointer and size
bookkeeping, so a host stand-in can prove both directions: it accepts the intended
binding and refuses every way of getting it wrong. Nothing here runs a kernel or
allocates device memory - see tools/host_cuda_stand_in.py for that limit.
"""
from __future__ import annotations
import subprocess
import tempfile
from pathlib import Path

from host_cuda_stand_in import build

CPP = r'''
#include "strata/core/layer.hpp"
#include "strata/core/session.hpp"
#include "strata/program/orin_four_slot_cuda.hpp"
#include <array>
#include <cassert>
#include <cstdint>
#include <cstring>
#include <utility>
#include <iostream>
#include <string_view>
using namespace strata::program::orin_four_slot;

// The Q4-Lite shape the shared carve is restricted to: 40 layers, every 4th one
// full attention (10 QSA layers), 2 KV heads, 256-wide heads.
static strata::core::ModelGeometry q4_lite() {
    strata::core::ModelGeometry g;
    g.n_layers = 40; g.qsa_interval = 4; g.n_head_kv = 2; g.head_dim = 256;
    return g;
}

struct Views {
    std::array<strata::core::QsaState, 10> states[4];
    std::array<std::array<int32_t, 1>, 4> maps;   // one shared read-back buffer is enough here
    std::array<strata::core::SessionState, 4> sessions;
    std::array<strata::core::SessionState*, 4> view{};
};

static constexpr uint64_t kCode = (uint64_t) Pool::physical_cells * 2ull * 256;   // K codes for one layer: the whole
                                                                                   // pool, 2 KV heads, 256-wide heads
static constexpr uint64_t kScale = kCode / 64 * 2;                 // one FP16 scale per 64 values
static constexpr uint64_t kLayer = 2 * kCode + 2 * kScale;         // 1,107,296,256 for a 1048576-cell pool
static constexpr uint64_t kPayload = 10ull * kLayer;               // 10 QSA layers: 11,072,962,560
static constexpr uintptr_t kBase = 0x100000000000ull;              // a fake device address

static void build(Views& v, uintptr_t base, uint64_t payload_bytes, const std::string_view mode) {
    for (unsigned b = 0; b < 4; ++b) {
        for (int64_t j = 0; j < 10; ++j) {
            auto& q = v.states[b][(size_t) j];
            const uintptr_t at = base + (uint64_t) j * kLayer;
            // A gap in one layer's tiling is applied to every slot, so the sharing
            // check cannot mask it.
            const uintptr_t gap = (mode == "gap" && j == 4) ? 4096 : 0;
            q.k_q = (int8_t*)(at + gap); q.v_q = (int8_t*)(at + kCode + gap);
            q.k_scale = (uint16_t*)(at + 2 * kCode + gap); q.v_scale = (uint16_t*)(at + 2 * kCode + kScale + gap);
            if (mode == "outside" && b == 2 && j == 7) q.v_scale = (uint16_t*)(base + payload_bytes);
            if (mode == "unshared" && b == 1 && j == 3) q.k_q = (int8_t*)(at + 16);
            q.page_table = v.maps[b].data();
            q.max_cells = Pool::conversation_cells; q.n_pages = Pool::conversation_cells / Pool::block_cells;
            q.n_slots = Pool::physical_cells / Pool::block_cells;
            q.kv_shared_q8 = true; q.kv_int8 = true; q.kv_mode = 0; q.kv_elastic = -1;
            if (mode == "view") q.n_slots += 1;
        }
        v.sessions[b].qsa_states = v.states[b].data();
        v.sessions[b].qsa_alloc = 10; v.sessions[b].qsa_ord0 = 0;
        v.sessions[b].max_cells = Pool::conversation_cells;
        v.view[b] = &v.sessions[b];
    }
}

int main(int argc, char** argv) {
    const std::string_view mode = argc > 1 ? argv[1] : "ok";
    const uint64_t payload = mode == "payload" ? kPayload - 4096 : kPayload;
    const int64_t cells = mode == "capacity" ? Pool::conversation_cells - 4 : Pool::conversation_cells;
    Views v; build(v, kBase, payload, mode);
    strata::core::OrinSharedQ8Backing backing{reinterpret_cast<void*>(kBase), payload};
    BindingReport r{};
    const int maps_read = mode == "map" ? 1 : 0;   // stand-in: 1 means "a map is not all -1"
    const char* why = verify_shared_binding(v.view, q4_lite(), cells, backing,
                                           [&](const strata::core::QsaState&) { return maps_read; }, r);
    if (mode == "ok") {
        if (why) { std::cerr << "unexpected refusal: " << why << '\n'; return 1; }
        assert(!why);
        assert(r.payload_bytes == kPayload && r.arrays == 40 && r.layers == 10 && r.maps == 4);
        assert(r.logical_pages == 65536 && r.physical_slots == 262144 && r.physical_slots != r.logical_pages);
        std::cout << "binding ok payload=" << r.payload_bytes << " arrays=" << r.arrays
                  << " logical_pages=" << r.logical_pages << " physical_slots=" << r.physical_slots << '\n';
        return 0;
    }
    const std::pair<std::string_view, std::string_view> expected[] = {
        {"map", "map is not empty"}, {"view", "unsupported KV view"}, {"outside", "array outside the shared payload"},
        {"unshared", "slots do not share the same array"}, {"gap", "the payload is not tiled exactly"},
        {"payload", "payload size is not layers x arrays"}, {"capacity", "payload or capacity mismatch"},
    };
    for (const auto& e : expected) if (e.first == mode) {
        assert(why && why == e.second);   // refused, with the reason the probe prints
        std::cout << "refused: " << why << '\n';
        return 0;
    }
    std::cerr << "unknown mode\n"; return 2;
}
'''


def main():
    with tempfile.TemporaryDirectory(prefix='orin-shared-binding-') as scratch:
        binary = build({'binding.cpp': CPP}, Path(scratch), 'binding.cpp')
        subprocess_ok = True
        for mode in ('ok', 'map', 'view', 'outside', 'unshared', 'gap', 'payload', 'capacity'):
            result = subprocess.run([binary, mode], capture_output=True, text=True, timeout=10)
            assert result.returncode == 0, (mode, result.stdout, result.stderr)
            if mode == 'ok':
                assert 'logical_pages=65536 physical_slots=262144' in result.stdout, result.stdout
            else:
                assert result.stdout.startswith('refused: '), (mode, result.stdout)
    print('four-slot shared binding host stand-in: one accepted binding and seven refusals, as the probe states them')


if __name__ == '__main__':
    main()
