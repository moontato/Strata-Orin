// Device storage and map transaction for the restricted Linux SM87 probe.
#pragma once

#include "strata/core/orin_shared_kv_pool.hpp"
#include "strata/core/orin_shared_q8.hpp"
#include "strata/core/session.hpp"
#include "strata/kernels/kv_q8.hpp"
#include "strata/program/orin_four_slot_probe.hpp"
#include <cuda_runtime.h>
#include <algorithm>
#include <array>
#include <vector>

namespace strata::program::orin_four_slot {

using Pool = strata::core::OrinSharedKvPool;
using strata::core::SessionState;

struct Storage {
    std::array<SessionState, 3> extra;
    std::array<SessionState*, 4> view{};
    std::array<void*, 4> private_base{};
    std::array<void*, 3> ple_emb{}, ple_scratch{};
    core::OrinSharedQ8Backing backing{};
    uint64_t arena_bytes = 0;

    Storage() = default;
    Storage(const Storage&) = delete;
    Storage& operator=(const Storage&) = delete;

    static void checked(cudaError_t e, const char* where) {
        if (e != cudaSuccess) {
            std::fprintf(stderr, "strata: four-slot CUDA %s: %s\n", where, cudaGetErrorString(e));
            failstop(where);
        }
    }

    bool init(const core::ModelGeometry& g, int64_t cells, int64_t k, SessionState& main) {
        backing.bytes = core::orin_shared_q8_payload_bytes(g);
        arena_bytes = core::session_shared_q8_bytes(g, cells, k);
        if (backing.bytes != core::kOrinSharedQ8PayloadBytes || arena_bytes == 0 ||
            cudaMalloc(&backing.base, backing.bytes) != cudaSuccess) {
            std::fprintf(stderr, "strata: four-slot shared payload allocation refused\n");
            return false;
        }
        checked(cudaMemsetAsync(backing.base, 0, backing.bytes, nullptr), "shared payload touch submission");
        checked(cudaDeviceSynchronize(), "shared payload touch fence");
        std::fprintf(stderr, "strata: four-slot payload touched bytes=%llu\n", (unsigned long long) backing.bytes);
        view = {&main, &extra[0], &extra[1], &extra[2]};
        for (unsigned b = 0; b < view.size(); ++b) {
            if (cudaMalloc(&private_base[b], arena_bytes) != cudaSuccess ||
                !core::session_init_shared_q8(g, cells, k, private_base[b], arena_bytes, backing, *view[b])) {
                std::fprintf(stderr, "strata: four-slot private session allocation/init refused at slot %u\n", b);
                return false;
            }
        }
        return true;
    }

    ~Storage() {
        if (!backing.base) return;
        checked(cudaDeviceSynchronize(), "storage teardown fence");
        for (unsigned b = 0; b < view.size(); ++b) {
            if (view[b] && view[b]->qsa_states) {
                core::session_release(*view[b]);
                delete[] view[b]->qsa_states;
                view[b]->qsa_states = nullptr;
            }
            if (private_base[b]) checked(cudaFree(private_base[b]), "free private arena");
        }
        for (auto p : ple_emb) if (p) checked(cudaFree(p), "free private PLE embedding");
        for (auto p : ple_scratch) if (p) checked(cudaFree(p), "free private PLE scratch");
        checked(cudaFree(backing.base), "free shared payload");
    }
};

struct BindingReport {
    uint64_t payload_bytes = 0, logical_pages = 0, physical_slots = 0;
    uint32_t arrays = 0, layers = 0, maps = 0;
};

/// Pure bookkeeping over initialized views: no allocation and no map write.
/// It answers one question - do the four sessions share exactly one resident
/// INT8 K/V payload, each with a private map of the logical size? `read_map`
/// is the caller's device readback and returns non-zero when a map is not all
/// -1. A non-null return names the reason and the probe must not start.
template <class MapRead>
const char* verify_shared_binding(const std::array<SessionState*, 4>& views, const core::ModelGeometry& g,
                                  int64_t max_cells, const core::OrinSharedQ8Backing& payload,
                                  MapRead read_map, BindingReport& out) {
    out = {};
    if (!payload.base || max_cells != (int64_t) Pool::conversation_cells) return "payload or capacity mismatch";
    const uint64_t logical_pages = (uint64_t) Pool::conversation_cells / Pool::block_cells;
    const uint64_t physical_slots = (uint64_t) Pool::physical_cells / Pool::block_cells;
    const uint64_t rows = physical_slots * Pool::block_cells * (uint64_t) g.n_head_kv;   // one row per cell
    const uint64_t code = rows * (uint64_t) g.head_dim;
    const uint64_t scale = code / strata::kernels::KV_Q8_GROUP * sizeof(uint16_t);
    const uint64_t layer_bytes = 2 * code + 2 * scale;
    const uintptr_t lo = reinterpret_cast<uintptr_t>(payload.base);
    if (payload.bytes != (uint64_t) g.n_qsa_layers() * layer_bytes) return "payload size is not layers x arrays";
    std::vector<std::pair<uintptr_t, uintptr_t>> ranges;
    std::vector<std::array<const void*, 4>> first((size_t) g.n_qsa_layers());
    uint64_t covered = 0;
    for (unsigned b = 0; b < views.size(); ++b) {
        if (!views[b]) return "missing session view";
        const SessionState& s = *views[b];
        if (s.max_cells != max_cells || s.qsa_alloc != g.n_qsa_layers() || s.qsa_ord0 != 0)
            return "session range mismatch";
        for (int64_t j = 0; j < s.qsa_alloc; ++j) {
            const auto& q = s.qsa_states[s.qsa_ord0 + j];
            if (q.max_cells != max_cells || !q.kv_shared_q8 || q.kv_mode != 0 || q.kv_elastic >= 0 ||
                !q.kv_int8 || q.kv_q4 || q.kv_hybrid || q.kv_rot || !q.page_table ||
                q.n_pages != (int64_t) logical_pages || q.n_slots != (int64_t) physical_slots)
                return "unsupported KV view";
            if (read_map(q) != 0) return "map is not empty";
            const void* arrays[4] = {q.k_q, q.v_q, q.k_scale, q.v_scale};
            const uint64_t sizes[4] = {code, code, scale, scale};
            for (int a = 0; a < 4; ++a) {
                const auto addr = reinterpret_cast<uintptr_t>(arrays[a]);
                if (!arrays[a] || addr < lo || sizes[a] > payload.bytes ||
                    addr - lo > payload.bytes - sizes[a]) return "array outside the shared payload";
                if (b == 0) {                       // the tiling is proved once; the others must match it
                    ranges.emplace_back(addr, addr + sizes[a]);
                    covered += sizes[a];
                    first[(size_t) j][a] = arrays[a];
                } else if (first[(size_t) j][a] != arrays[a]) return "slots do not share the same array";
            }
        }
    }
    std::sort(ranges.begin(), ranges.end());
    uintptr_t at = lo;
    for (const auto& r : ranges) {
        if (r.first != at) return "the payload is not tiled exactly";   // a gap means the tiling is not the payload
        at = r.second;
    }
    if (covered != payload.bytes || at != lo + payload.bytes || ranges.size() != (size_t) g.n_qsa_layers() * 4)
        return "the payload is not tiled exactly";
    out.payload_bytes = payload.bytes; out.arrays = (uint32_t) ranges.size(); out.layers = (uint32_t) g.n_qsa_layers();
    out.maps = (uint32_t) views.size(); out.logical_pages = logical_pages; out.physical_slots = physical_slots;
    return nullptr;
}

// One ticket at a time. Device map addresses do not change; copy only the new
// span before launching any reader. Do not publish an acknowledgement to the
// client until finish(). Every failure after submission is process-fatal.
class MapTransaction {
    Pool& pool_;
    Pool::Ticket ticket_;
    bool done_ = false;
public:
    MapTransaction(Pool& p, Pool::Ticket t) : pool_(p), ticket_(t) {
        if (!pool_.acknowledge_reservation(t)) failstop("invalid map reservation");
        Storage::checked(cudaDeviceSynchronize(), "previous windows before map submission");
        if (!pool_.submitted(t)) failstop("invalid map submission");
    }
    MapTransaction(const MapTransaction&) = delete;
    MapTransaction& operator=(const MapTransaction&) = delete;
    [[noreturn]] void fail(const char* why) {
        pool_.device_failure(ticket_);
        failstop(why);
    }
    ~MapTransaction() { if (!done_) fail("unfenced map transaction"); }

    uint32_t install(SessionState& s, uint32_t old_pages, std::vector<int32_t>& staging) {
        const uint32_t end = pool_.pending_pages(ticket_);
        if (end < old_pages || end > staging.size()) fail("bad logical map span");
        if (end == old_pages) return 0;
        uint32_t nonidentity = 0;
        for (uint32_t i = old_pages; i < end; ++i) {
            uint32_t page;
            if (!pool_.pending_page(ticket_, i, page) || page >= pool_.physical_page_count()) fail("bad physical page");
            staging[i] = (int32_t) page;
            nonidentity += i != page;
        }
        const size_t bytes = (end - old_pages) * sizeof(int32_t);
        for (int64_t j = 0; j < s.qsa_alloc; ++j) {
            const auto& q = s.qsa_states[s.qsa_ord0 + j];
            if (!q.page_table || end > q.n_pages || q.n_slots != pool_.physical_page_count() ||
                cudaMemcpy(q.page_table + old_pages, staging.data() + old_pages, bytes, cudaMemcpyHostToDevice) != cudaSuccess)
                fail("publish device map span");
        }
        if (cudaDeviceSynchronize() != cudaSuccess) fail("publish device map fence");
        return nonidentity;
    }
    uint32_t clear_suffix(SessionState& s, uint32_t old_pages, std::vector<int32_t>& staging) {
        const uint32_t kept_pages = pool_.pending_pages(ticket_);
        if (done_ || kept_pages >= old_pages || staging.size() < old_pages) fail("bad logical checkpoint suffix");
        for (uint32_t i = kept_pages; i < old_pages; ++i) staging[i] = -1;
        const size_t bytes = (old_pages - kept_pages) * sizeof(int32_t);
        for (int64_t j = 0; j < s.qsa_alloc; ++j) {
            const auto& q = s.qsa_states[s.qsa_ord0 + j];
            if (!q.page_table || old_pages > q.n_pages || q.n_slots != pool_.physical_page_count() ||
                cudaMemcpy(q.page_table + kept_pages, staging.data() + kept_pages, bytes, cudaMemcpyHostToDevice) != cudaSuccess)
                fail("clear device checkpoint map suffix");
        }
        if (cudaDeviceSynchronize() != cudaSuccess) fail("clear device checkpoint map suffix fence");
        return old_pages - kept_pages;
    }
    void finish() {
        if (cudaDeviceSynchronize() != cudaSuccess || !pool_.fence_success(ticket_)) fail("map completion fence");
        done_ = true;
    }
};

} // namespace strata::program::orin_four_slot
