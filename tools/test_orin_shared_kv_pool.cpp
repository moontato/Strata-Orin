#include "strata/core/orin_shared_kv_pool.hpp"
#include <cassert>
#include <cstdint>
#include <cstdlib>
#include <new>
#include <iostream>
#include <random>
#include <set>
#include <stdexcept>

static bool count_allocations = false;
static size_t allocations = 0;
void* operator new(std::size_t n) {
    if (count_allocations) ++allocations;
    if (void* p = std::malloc(n ? n : 1)) return p;
    throw std::bad_alloc();
}
void operator delete(void* p) noexcept { std::free(p); }
void operator delete(void* p, std::size_t) noexcept { std::free(p); }

using Pool = strata::core::OrinSharedKvPool;
using Handle = Pool::Handle;
using Ticket = Pool::Ticket;

static void finish(Pool& p, Ticket t) {
    assert(p.acknowledge_reservation(t)); assert(p.submitted(t)); assert(p.fence_success(t));
}
static void defaults_and_geometry() {
    Pool p;
    assert(p.geometry().physical == 1048576 && p.geometry().per_slot == 262144 && p.geometry().block == 4);
    assert(p.physical_page_count() == 262144 && p.usable_physical_cells() == 1048576);
    assert(p.free_pages() == 262144 && p.allocated_pages() == 0);
    bool threw = false;
    try { Pool bad({10, 11, 2}); } catch (const std::invalid_argument&) { threw = true; }
    assert(threw);
    Pool partial({10, 9, 4});
    Ticket t; Handle h;
    assert(!partial.acquire(0, 9, t, h)); // 3 whole blocks cannot fit into 10 cells
    assert(partial.free_pages() == 2 && partial.physical_page_count() == 2);
    assert(partial.geometry().physical == 10 && partial.usable_physical_cells() == 8);
    assert(partial.acquire(0, 8, t, h)); finish(partial, t);
    assert(partial.free_pages() == 0);
}
static void transactions() {
    Pool p({20, 12, 4}), other({20, 12, 4});
    Ticket t, stale; Handle h, next, discarded;
    assert(!p.acquire(4, 1, t, h));
    assert(!p.acquire(0, 13, t, h));
    assert(p.acquire(0, 5, t, h)); stale = t;
    assert(!p.valid(h) && p.pending_pages(t) == 2 && p.free_pages() == 3 && p.allocated_pages() == 2);
    Ticket blocked; Handle blocked_handle;
    assert(!p.acquire(1, 1, blocked, blocked_handle));
    assert(!p.submitted(t)); assert(p.acknowledge_reservation(t));
    assert(!p.acknowledge_reservation(t));
    uint32_t a, b; assert(p.pending_page(t, 0, a) && p.pending_page(t, 1, b) && a != b);
    assert(!p.pending_page(t, 2, a) && !other.pending_page(t, 0, a));
    assert(!p.fence_success(t)); assert(p.rollback(t));
    assert(!p.rollback(t) && p.free_pages() == 5);
    discarded = h;
    assert(p.acquire(0, 5, t, h) && h.generation != discarded.generation);
    finish(p, t); assert(p.valid(h) && !p.valid(discarded) && !other.valid(h));
    assert(p.cells(h) == 5 && p.page(h, 0, a) && p.page(h, 1, b));
    assert(!p.grow(h, 5, t) && !p.grow(h, 13, t));
    assert(p.grow(h, 12, t)); assert(!p.page(h, 0, a));
    assert(!p.release(h, stale)); assert(p.rollback(t));
    assert(p.cells(h) == 5 && p.page(h, 1, a) && a == b);
    assert(p.grow(h, 12, t)); finish(p, t); assert(p.cells(h) == 12);
    assert(p.reset(h, t, next)); assert(!p.valid(next));
    assert(p.rollback(t) && p.valid(h) && !p.valid(next));
    discarded = next;
    assert(p.reset(h, t, next)); finish(p, t);
    assert(!p.valid(discarded));
    assert(!p.valid(h) && p.valid(next) && p.cells(next) == 0 && p.free_pages() == 5);
    h = next; assert(p.grow(h, 1, t)); finish(p, t);
    assert(p.release(h, t)); assert(p.acknowledge_reservation(t)); assert(p.submitted(t)); assert(!p.rollback(t));
    assert(p.fence_success(t)); assert(!p.valid(h) && p.free_pages() == 5);
    assert(p.acquire(0, 1, t, next)); finish(p, t); assert(!p.valid(h));
    assert(!p.fence_success(stale));
}
static void production_and_no_allocations() {
    // The geometry the serving lane starts with: four leases of 262144 cells over exactly 1048576 physical cells.
    Pool p; Ticket t; Handle h[Pool::slot_count];
    count_allocations = true;
    for (uint32_t slot = 0; slot < Pool::slot_count; ++slot) {
        assert(p.acquire(slot, 262144, t, h[slot]));
        assert(p.pending_pages(t) == 65536); finish(p, t);
    }
    assert(p.free_pages() == 0 && p.allocated_pages() == 262144);
    assert(!p.grow(h[0], 4, t));   // an owner cannot take a cell another owner holds, and the refusal takes nothing
    assert(p.committed_pages(h[0]) == 65536 && p.free_pages() == 0);
    assert(p.release(h[0], t)); finish(p, t);
    assert(p.acquire(0, 1, t, h[0])); assert(p.rollback(t));
    for (uint32_t slot = 1; slot < Pool::slot_count; ++slot) { assert(p.reset(h[slot], t, h[slot])); finish(p, t); }
    assert(p.free_pages() == 262144);
    count_allocations = false;
    assert(allocations == 0);
}
static void fail_closed() {
    Pool p({16, 8, 4}); Ticket a, b; Handle h, k;
    assert(p.acquire(0, 4, a, h)); finish(p, a);
    assert(p.acquire(1, 4, b, k)); finish(p, b);
    assert(p.grow(h, 8, a)); assert(!p.device_failure(a));
    assert(p.acknowledge_reservation(a)); assert(p.submitted(a)); assert(p.device_failure(a));
    assert(p.poisoned() && !p.valid(h) && !p.valid(k));
    assert(!p.fence_success(a) && !p.rollback(a) && !p.release(k, b));
    assert(!p.acquire(2, 1, b, k));
}
static void property() {
    Pool p({31, 13, 3}); // 10 physical pages; final cell is never assigned
    std::mt19937 rng(5281);
    Handle h[4]{}; bool active[4]{}; uint32_t sizes[4]{};
    for (int step = 0; step < 30000; ++step) {
        unsigned slot = rng() % 4, action = rng() % 4;
        Ticket t; Handle next; bool started = false;
        uint32_t target = rng() % 15;
        if (!active[slot]) { action = 0; started = p.acquire(slot, target, t, next); }
        else if (action == 1) started = p.grow(h[slot], target, t);
        else if (action == 2) started = p.reset(h[slot], t, next);
        else if (action == 3) started = p.release(h[slot], t);
        if (started) {
            std::set<uint32_t> pending;
            for (uint32_t i = 0, id; i < p.pending_pages(t); ++i) {
                assert(p.pending_page(t, i, id) && id < 10 && pending.insert(id).second);
            }
            if (rng() % 4 == 0) assert(p.rollback(t));
            else {
                finish(p, t);
                if (action == 0) { active[slot] = true; h[slot] = next; sizes[slot] = target; }
                if (action == 1) sizes[slot] = target;
                if (action == 2) { assert(!p.valid(h[slot])); h[slot] = next; sizes[slot] = 0; }
                if (action == 3) { assert(!p.valid(h[slot])); active[slot] = false; sizes[slot] = 0; }
            }
        }
        std::set<uint32_t> used;
        for (unsigned s = 0; s < 4; ++s) if (active[s]) {
            assert(p.valid(h[s]) && p.cells(h[s]) == sizes[s]);
            for (uint32_t i = 0, id; i < (sizes[s] + 2) / 3; ++i) {
                assert(p.page(h[s], i, id) && id < 10 && used.insert(id).second);
            }
        }
        assert(used.size() + p.free_pages() == 10);
    }
}
int main() { defaults_and_geometry(); transactions(); production_and_no_allocations(); fail_closed(); property(); std::cout << "orin shared KV ledger tests passed\n"; }
