#pragma once

#include <atomic>
#include <cstdint>
#include <limits>
#include <stdexcept>
#include <vector>

namespace strata::core {

// Host-only ledger. The backend owns the actual, upfront-allocated KV storage and
// stable device maps. Externally serialize *all* calls and device use. A successful
// fence must cover every prior reader/writer before reset/release or map publication.
// Page IDs are copied out, never pointers to live graph arguments. The backend must
// stage a map from pending_page(), then publish it only after its successful fence.
class OrinSharedKvPool {
public:
    static constexpr uint32_t slot_count = 4;
    // Four leases of 262,144 cells each, and nothing shared between them: the pool holds exactly what the four
    // owners can be given, so no lease is ever handed a cell another lease holds.  1,048,576 cells is 262,144
    // physical pages of block_cells=4, and the resident KV payload is sized from the same number
    // (strata/core/orin_shared_q8.hpp).
    static constexpr uint32_t physical_cells = 1048576;
    static constexpr uint32_t conversation_cells = 262144;
    static constexpr uint32_t block_cells = 4;
    struct Geometry { uint32_t physical = physical_cells, per_slot = conversation_cells, block = block_cells; };
    struct Handle { uint64_t pool = 0, generation = 0; uint32_t slot = slot_count; };
    struct Ticket { uint64_t pool = 0, serial = 0; uint32_t slot = slot_count; };
    enum class Operation { none, acquire, grow, reset, release, restore_checkpoint };

    OrinSharedKvPool() : OrinSharedKvPool(Geometry{}) {}
    explicit OrinSharedKvPool(Geometry g) : geometry_(g), id_(next_id()) {
        if (!g.physical || !g.per_slot || !g.block || g.per_slot > g.physical || g.block > g.physical)
            throw std::invalid_argument("invalid shared KV geometry");
        pages_ = g.physical / g.block; // Never offer a partial physical block.
        max_pages_ = g.per_slot / g.block + (g.per_slot % g.block != 0);
        free_.reserve(pages_);
        for (uint32_t i = pages_; i > 0; --i) free_.push_back(i - 1);
        for (auto& s : slots_) s.map.reserve(max_pages_);
    }
    OrinSharedKvPool(const OrinSharedKvPool&) = delete;
    OrinSharedKvPool& operator=(const OrinSharedKvPool&) = delete;
    OrinSharedKvPool(OrinSharedKvPool&&) = delete;
    OrinSharedKvPool& operator=(OrinSharedKvPool&&) = delete;

    bool poisoned() const { return poisoned_; }
    uint32_t physical_page_count() const { return pages_; }
    uint32_t usable_physical_cells() const { return pages_ * geometry_.block; }
    uint32_t free_pages() const { return static_cast<uint32_t>(free_.size()); }
    uint32_t allocated_pages() const { return pages_ - free_pages(); }
    Geometry geometry() const { return geometry_; }
    bool valid(Handle h) const {
        return !poisoned_ && h.pool == id_ && h.slot < slot_count && slots_[h.slot].active &&
               slots_[h.slot].generation == h.generation;
    }
    // Published state remains unchanged until finish; deny access during a pending
    // operation so callers cannot accidentally use a map while it is being replaced.
    bool page(Handle h, uint32_t index, uint32_t& physical_page) const {
        if (!valid(h)) return false;
        const auto& s = slots_[h.slot];
        if (s.op != Operation::none || index >= s.committed_pages) return false;
        physical_page = s.map[index]; return true;
    }
    uint32_t cells(Handle h) const {
        return valid(h) && slots_[h.slot].op == Operation::none ? slots_[h.slot].cells : 0;
    }
    uint32_t committed_pages(Handle h) const {
        return valid(h) && slots_[h.slot].op == Operation::none ? slots_[h.slot].committed_pages : 0;
    }
    // A checkpoint restore is a fenced contraction of the same handle.  The prefix page IDs remain owned by the
    // slot; pages past the checkpoint are returned to the ledger only after the device completion fence succeeds.
    bool checkpoint_restore(Handle h, uint32_t cells, Ticket& t) {
        if (!valid(h) || !cells || cells >= slots_[h.slot].cells) return false;
        return begin(h.slot, Operation::restore_checkpoint, cells, t);
    }
    bool acquire(uint32_t slot, uint32_t cells, Ticket& t, Handle& future) {
        if (poisoned_ || slot >= slot_count) return false;
        auto& s = slots_[slot];
        if (s.active || s.op != Operation::none || s.last_generation == UINT64_MAX) return false;
        if (!begin(slot, Operation::acquire, cells, t)) return false;
        s.pending_generation = ++s.last_generation;
        future = Handle{id_, s.pending_generation, slot}; return true;
    }
    bool grow(Handle h, uint32_t cells, Ticket& t) {
        if (!valid(h) || cells <= slots_[h.slot].cells) return false;
        return begin(h.slot, Operation::grow, cells, t);
    }
    // Reset invalidates the old handle upon successful completion, even at zero cells.
    bool reset(Handle h, Ticket& t, Handle& future) {
        if (!valid(h) || slots_[h.slot].last_generation == UINT64_MAX) return false;
        if (!begin(h.slot, Operation::reset, 0, t)) return false;
        auto& s = slots_[h.slot];
        s.pending_generation = ++s.last_generation;
        future = Handle{id_, s.pending_generation, h.slot}; return true;
    }
    bool release(Handle h, Ticket& t) {
        return valid(h) && begin(h.slot, Operation::release, 0, t);
    }
    bool pending_page(Ticket t, uint32_t index, uint32_t& physical_page) const {
        if (!ticket_valid(t)) return false;
        const auto& s = slots_[t.slot];
        if (index >= s.target_pages) return false;
        physical_page = s.map[index]; return true;
    }
    uint32_t pending_pages(Ticket t) const { return ticket_valid(t) ? slots_[t.slot].target_pages : 0; }
    // The backend acknowledges the reservation before submitting any device work.
    // Acknowledgement alone does not publish the map or prevent rollback.
    bool acknowledge_reservation(Ticket t) {
        if (!ticket_valid(t) || slots_[t.slot].acknowledged) return false;
        slots_[t.slot].acknowledged = true; return true;
    }
    // Call BEFORE submitting any device work, including map publication or work
    // that reads old pages. Thereafter only fence_success or device_failure is safe.
    bool submitted(Ticket t) {
        if (!ticket_valid(t) || !slots_[t.slot].acknowledged || slots_[t.slot].submitted) return false;
        slots_[t.slot].submitted = true; return true;
    }
    bool rollback(Ticket t) {
        if (!ticket_valid(t)) return false;
        auto& s = slots_[t.slot];
        if (s.submitted) return false;
        while (s.map.size() > s.committed_pages) { free_.push_back(s.map.back()); s.map.pop_back(); }
        clear(s); return true;
    }
    // Caller proves the fence succeeded and covers all relevant device work.
    bool fence_success(Ticket t) {
        if (!ticket_valid(t) || !slots_[t.slot].submitted) return false;
        auto& s = slots_[t.slot];
        if (s.op == Operation::reset || s.op == Operation::release) {
            while (!s.map.empty()) { free_.push_back(s.map.back()); s.map.pop_back(); }
        }
        if (s.op == Operation::restore_checkpoint) {
            while (s.map.size() > s.target_pages) {
                free_.push_back(s.map.back());
                s.map.pop_back();
            }
        }
        if (s.op == Operation::acquire) s.active = true;
        if (s.op == Operation::acquire || s.op == Operation::reset) s.generation = s.pending_generation;
        if (s.op == Operation::release) s.active = false;
        s.cells = s.target_cells; s.committed_pages = s.target_pages;
        clear(s); return true;
    }
    // Unknown device completion can affect old pages and other slots: permanently
    // poison the whole ledger; no pages or handles can subsequently be reused.
    bool device_failure(Ticket t) {
        if (!ticket_valid(t) || !slots_[t.slot].submitted) return false;
        poisoned_ = true; return true;
    }
private:
    struct Slot {
        std::vector<uint32_t> map;
        uint64_t generation = 0, last_generation = 0, pending_generation = 0, serial = 0;
        uint32_t cells = 0, committed_pages = 0, target_cells = 0, target_pages = 0;
        Operation op = Operation::none;
        bool active = false, acknowledged = false, submitted = false;
    };
    static uint64_t next_id() {
        static std::atomic<uint64_t> counter{0};
        uint64_t n = counter.load(std::memory_order_relaxed);
        do { if (n == UINT64_MAX) throw std::overflow_error("shared KV pool IDs exhausted"); }
        while (!counter.compare_exchange_weak(n, n + 1, std::memory_order_relaxed));
        return n + 1;
    }
    bool ticket_valid(Ticket t) const {
        return !poisoned_ && t.pool == id_ && t.slot < slot_count && t.serial != 0 &&
               slots_[t.slot].op != Operation::none && slots_[t.slot].serial == t.serial;
    }
    bool begin(uint32_t slot, Operation op, uint32_t cells, Ticket& t) {
        auto& s = slots_[slot];
        if (pending_ || s.op != Operation::none || cells > geometry_.per_slot || serial_ == UINT64_MAX) return false;
        const uint32_t count = cells / geometry_.block + (cells % geometry_.block != 0);
        const uint32_t extra = count > s.committed_pages ? count - s.committed_pages : 0;
        if (extra > free_.size()) return false;
        for (uint32_t i = 0; i < extra; ++i) { s.map.push_back(free_.back()); free_.pop_back(); }
        pending_ = true;
        s.op = op; s.serial = ++serial_; s.target_cells = cells; s.target_pages = count;
        t = Ticket{id_, s.serial, slot}; return true;
    }
    void clear(Slot& s) {
        s.op = Operation::none; s.serial = 0; s.acknowledged = false; s.submitted = false; pending_ = false;
    }
    Geometry geometry_;
    uint64_t id_, serial_ = 0;
    uint32_t pages_ = 0, max_pages_ = 0;
    bool poisoned_ = false, pending_ = false;
    std::vector<uint32_t> free_;
    Slot slots_[slot_count];
};

} // namespace strata::core
