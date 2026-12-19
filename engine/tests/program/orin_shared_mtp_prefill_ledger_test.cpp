// The sampled-MTP prompt transaction, replayed against the real shared-KV page ledger on a machine with no CUDA
// toolkit and no GPU.  Candidate 931124468d2 fail-stopped on the Orin with
//   protocol=pump: prefill unit refusal
//   backend=adapter: prompt page ledger disagrees with the prefill position
// and this file is why: the pool publishes an owner's cells only when a map transaction fences, so a prompt path that
// fences the whole chunk before its rows run leaves the ledger ahead of the prompt cursor - by exactly the chunk -
// and the adapter's own ledger check, reading the cursor after that fence, refuses on every batch.  Both orders are
// replayed here over the qualification workload's request sequence, on the pool the adapter runs on.
//
// What this proves: the ledger arithmetic, what the transaction fence publishes, and which order leaves the ledger
// claiming cells no row wrote.  What it cannot prove: the CUDA adapter's own behaviour (it needs a device), which
// tokens a wave accepts, or anything about a GPU.  That the adapter source uses the second order is checked by
// tools/check_orin_sampled_mtp_prefill_order.py.
#include "strata/core/orin_shared_kv_pool.hpp"

#include <algorithm>
#include <cstdint>
#include <cstdio>
#include <memory>
#include <stdexcept>
#include <string>
#include <vector>

namespace {

using Pool = strata::core::OrinSharedKvPool;

int failures = 0;

void check(bool ok, const std::string& what) {
    if (!ok) {
        ++failures;
        std::printf("  FAIL: %s\n", what.c_str());
    }
}

// The pool calls a map transaction makes, minus the device work: acknowledge, submit, then exactly one of fence or
// failure.  The pool publishes nothing until the fence, which is the whole point of the ordering below.
struct Transaction {
    Pool& pool;
    Pool::Ticket ticket;
    bool done = false;
    Transaction(Pool& p, Pool::Ticket t) : pool(p), ticket(t) {
        if (!pool.acknowledge_reservation(t)) throw std::runtime_error("reservation not acknowledged");
        if (!pool.submitted(t)) throw std::runtime_error("reservation not submitted");
    }
    Transaction(const Transaction&) = delete;
    Transaction& operator=(const Transaction&) = delete;
    uint32_t mapped_pages() const { return pool.pending_pages(ticket); }
    void finish() {
        if (!pool.fence_success(ticket)) throw std::runtime_error("completion fence refused");
        done = true;
    }
    ~Transaction() { if (!done) pool.device_failure(ticket); }
};

uint32_t pages_of(uint32_t cells) { return cells / Pool::block_cells + (cells % Pool::block_cells != 0); }

// An owner of the batch lane: the cells its rows wrote, the prompt cursor, and the handle that owns its pages.
struct Owner {
    Pool& pool;
    uint32_t slot;
    Pool::Handle handle;
    uint32_t written = 0;
    uint32_t cursor = 0;
    bool released = false;
    Owner(Pool& p, uint32_t s) : pool(p), slot(s), handle(acquire(p, s)) {}
    uint32_t ledger() const { return pool.cells(handle); }
    uint32_t pages() const { return pool.committed_pages(handle); }

    static Pool::Handle acquire(Pool& p, uint32_t s) {
        Pool::Ticket ticket;
        Pool::Handle handle;
        if (!p.acquire(s, 0, ticket, handle)) throw std::runtime_error("acquire refused");
        Transaction tx(p, ticket);
        tx.finish();
        if (p.cells(handle) != 0) throw std::runtime_error("a new owner must start with no cells");
        return handle;
    }
};

// Candidate 931124468d2's order: grow to the end of the chunk, fence, and only then run the rows on those pages.
// `read_after_fence` is what the adapter read as "the ledger before this chunk", which is where the board's
// disagreement came from.
uint32_t chunk_commit_then_write(Owner& owner, uint32_t end, uint32_t& read_after_fence) {
    Pool::Ticket ticket;
    if (!owner.pool.grow(owner.handle, end, ticket)) throw std::runtime_error("grow refused");
    Transaction tx(owner.pool, ticket);
    tx.finish();                       // the ledger moves here, before any row ran
    read_after_fence = owner.ledger();
    owner.written += end - owner.cursor;
    owner.cursor = end;                // the prompt cursor catches up only after the rows
    return read_after_fence;
}

// The qualified serial serving order (prefill_unit in orin_shared_serve_cuda.hpp), which the batch lane now uses:
// reserve, publish the map, run the rows on it, then fence.  The ledger and the cursor move together, after the write.
uint32_t chunk_write_then_commit(Owner& owner, uint32_t end, uint32_t& read_before_reserve) {
    read_before_reserve = owner.ledger();
    Pool::Ticket ticket;
    if (!owner.pool.grow(owner.handle, end, ticket)) throw std::runtime_error("grow refused");
    Transaction tx(owner.pool, ticket);
    (void) tx.mapped_pages();          // the new pages are published here, and the rows run on them below
    owner.written += end - owner.cursor;
    owner.cursor = end;                // rows ran on the published map, inside the transaction
    tx.finish();                       // ... and only now does the ledger claim those cells
    return read_before_reserve;
}

// One batch prompt unit over `length` prompt tokens: the chunk of length - 1 cells, then the final prompt row.  The
// engine's prefill chunk is 1024 and a rendered diagnostic prompt is far shorter, so the chunk is one unit.
void prompt_unit(Owner& owner, uint32_t length, bool fixed_order) {
    const uint32_t chunk = 1024;
    while (owner.cursor + 1 < length) {
        const uint32_t written_before = owner.written;
        const uint32_t count = std::min<uint32_t>(chunk, length - 1 - owner.cursor);
        uint32_t seen = 0;
        if (fixed_order) {
            const uint32_t read = chunk_write_then_commit(owner, owner.cursor + count, seen);
            check(read == written_before && read == owner.ledger() - count,
                  "the pre-chunk ledger equals the cells this owner has already written");
            (void) count;
        } else {
            chunk_commit_then_write(owner, owner.cursor + count, seen);
        }
    }
    const uint32_t written_before = owner.written;
    uint32_t seen = 0;
    if (fixed_order) {
        chunk_write_then_commit(owner, length, seen);   // the final prompt row, same order
        check(seen == written_before, "the final prompt row starts at the ledger it was promised");
    } else {
        chunk_commit_then_write(owner, length, seen);
    }
}

// A wave over one owner: plan current + draft (two cells), run them, commit the accepted prefix, and let a rejected
// draft return its cell to the pool - the batch lane's acceptance and rejection transitions.
void wave(Owner& owner, bool accept_draft) {
    const uint32_t before = owner.ledger();
    if (before != owner.written) check(false, "a wave starts with the ledger equal to the cells written");
    Pool::Ticket ticket;
    if (!owner.pool.grow(owner.handle, before + 2, ticket)) throw std::runtime_error("wave grow refused");
    Transaction tx(owner.pool, ticket);
    (void) tx.mapped_pages();
    tx.finish();                       // the wave's candidate cells are mapped before the rows run
    const uint32_t accepted = accept_draft ? 2u : 1u;
    owner.written += accepted;
    owner.cursor += accepted;
    const uint32_t committed = before + accepted;
    if (committed != owner.ledger()) {
        Pool::Ticket shrink;
        if (!owner.pool.checkpoint_restore(owner.handle, committed, shrink))
            throw std::runtime_error("wave contraction refused");
        Transaction back(owner.pool, shrink);
        (void) back.mapped_pages();
        back.finish();
    }
    check(owner.ledger() == owner.written, "after a wave the ledger equals the accepted cells");
    check(owner.pages() == pages_of(owner.written), "a rejected draft releases only the page it needed");
}

void defective_order() {
    std::printf("the order candidate 931124468d2 used (fence the chunk, then run it):\n");
    Pool pool;
    Owner owner(pool, 0);
    const uint32_t length = 43;                  // a rendered prompt plus its chat wrapper, partial last page
    const uint32_t cursor_at_the_check = owner.cursor;
    const uint32_t written_at_the_check = owner.written;
    uint32_t read_after_fence = 0;
    chunk_commit_then_write(owner, length - 1, read_after_fence);
    const uint32_t disagreement = read_after_fence > cursor_at_the_check ? read_after_fence - cursor_at_the_check : 0;
    std::printf("  cursor=%u written=%u ledger the adapter read after the fence=%u disagreement=%u cells\n",
                cursor_at_the_check, written_at_the_check, read_after_fence, disagreement);
    check(disagreement == length - 1,
          "committing a chunk before its rows run puts the ledger ahead of the prompt cursor by the whole chunk");
    check(!pool.poisoned(), "the fence itself succeeded: only the order was wrong");

    // The same step, refused after the fence: the ledger now claims cells no row ever wrote, and the next batch's
    // preflight ledger check would stop on them.
    Pool stalled_pool;
    Owner stalled(stalled_pool, 2);
    Pool::Ticket ticket;
    if (!stalled_pool.grow(stalled.handle, 40, ticket)) throw std::runtime_error("grow refused");
    { Transaction tx(stalled_pool, ticket); tx.finish(); }   // committed, then this owner's prefill refuses
    check(stalled.ledger() == 40 && stalled.written == 0,
          "a committed-but-unrun chunk leaves the ledger claiming 40 cells no row wrote");
}

void fixed_order() {
    std::printf("the order the qualified serial serving path uses (map, run, then fence):\n");
    Pool pool;
    // The harness's five batches: two single-owner baselines, a forward pair, a reverse pair, and a batch whose other
    // member is cancelled while this one finishes.
    const uint32_t prompts[5][2] = {{43, 0}, {41, 0}, {43, 41}, {41, 43}, {43, 41}};
    for (size_t batch = 0; batch < 5; ++batch) {
        std::vector<std::unique_ptr<Owner>> owners;
        uint32_t slot = 0;
        for (uint32_t member = 0; member < 2; ++member) {
            if (!prompts[batch][member]) continue;
            owners.push_back(std::make_unique<Owner>(pool, slot++));
        }
        for (size_t i = 0; i < owners.size(); ++i) prompt_unit(*owners[i], prompts[batch][i], true);
        for (const auto& owner : owners)
            check(owner->ledger() == owner->written && owner->written == owner->cursor &&
                  owner->pages() == pages_of(owner->written),
                  "prompt complete: ledger, written cells and cursor agree, pages cover a partial last page");
        uint32_t index = 0;
        if (batch == 4) {
            // The harness's cancellation case: one member is dropped while the other is mid-decode.
            wave(*owners[0], true);
            ++index;
            const uint32_t free_before = pool.free_pages();
            const uint32_t owned = owners[1]->pages();
            Pool::Ticket ticket;
            if (!pool.release(owners[1]->handle, ticket)) throw std::runtime_error("release refused");
            Transaction tx(pool, ticket);
            tx.finish();
            owners[1]->released = true;
            check(pool.free_pages() == free_before + owned, "a cancelled owner returns its pages to the pool");
            check(pool.cells(owners[0]->handle) == owners[0]->written,
                  "the survivor's ledger is untouched by the cancellation");
        }
        // Thirty-two output tokens allowed: sixteen waves, fourteen accepting current + draft, one rejecting the
        // draft, the last running without one - thirty cells written, inside the bound max_new sets.
        for (; index < 16; ++index) wave(*owners[0], index != 7 && index != 15);
        for (const auto& owner : owners) {
            if (owner->released) continue;   // a cancelled owner owns nothing any more
            check(owner->ledger() == owner->written, "after every wave the ledger equals the accepted cells");
        }
        check(owners[0]->written == prompts[batch][0] + 30 && owners[0]->written - prompts[batch][0] <= 32,
              "the owner wrote its waves' accepted cells and stayed inside max_new");
        for (auto& owner : owners) {
            if (owner->released) continue;
            Pool::Ticket ticket;
            if (!pool.release(owner->handle, ticket)) throw std::runtime_error("release refused");
            Transaction tx(pool, ticket);
            tx.finish();
            owner->released = true;
        }
        check(pool.free_pages() == pool.physical_page_count(), "a finished batch returns every page it owned");
    }

    // Page rounding both ways: a cursor on a page boundary, then a cursor inside the next page.
    Pool edge_pool;
    Owner exact(edge_pool, 3);
    uint32_t seen = 0;
    chunk_write_then_commit(exact, 40, seen);
    check(exact.ledger() == 40 && exact.pages() == 10, "a cursor on a page boundary owns exactly ten pages");
    chunk_write_then_commit(exact, 41, seen);
    check(exact.ledger() == 41 && exact.pages() == 11, "the next cell needs a fresh page, so the ledger grows by one");
    Pool::Ticket shrink;
    if (!edge_pool.checkpoint_restore(exact.handle, 40, shrink)) throw std::runtime_error("contraction refused");
    { Transaction back(edge_pool, shrink); back.finish(); }
    check(exact.ledger() == 40 && exact.pages() == 10, "a rejected cell that was the only cell in its page releases that page");
    check(exact.ledger() == exact.written - 1, "the ledger ends on the cells that were written");

    // The alignment candidate aac05ab88 met on the Orin: the discarded tail was not the only cell in its page, so the
    // contraction releases no page and there is no map suffix to clear (orin_shared_mtp_suffix_test.cpp).
    chunk_write_then_commit(exact, 43, seen);
    check(exact.ledger() == 43 && exact.pages() == 11, "three cells in the last page still owns the same eleven pages");
    Pool::Ticket mid;
    if (!edge_pool.checkpoint_restore(exact.handle, 42, mid)) throw std::runtime_error("mid-page contraction refused");
    { Transaction mid_back(edge_pool, mid); mid_back.finish(); }
    check(exact.ledger() == 42 && exact.pages() == 11, "a rejected cell inside the last page releases no page at all");
    check(exact.pages() == pages_of(exact.written - 1), "and the ledger still equals the cells that were written");
}

void ledger_constants() {
    Pool pool;
    check(pool.physical_page_count() == Pool::physical_cells / Pool::block_cells, "524288 physical cells stay 131072 pages");
    check(Pool::conversation_cells == 262144 && Pool::block_cells == 4, "per-owner capacity and block size unchanged");
    check(pool.free_pages() == pool.physical_page_count(), "the pool starts whole");
    Pool::Ticket ticket;
    Pool::Handle first;
    if (!pool.acquire(0, 0, ticket, first)) throw std::runtime_error("acquire refused");
    { Transaction tx(pool, ticket); tx.finish(); }
    if (!pool.grow(first, Pool::conversation_cells, ticket)) throw std::runtime_error("grow refused");
    { Transaction tx(pool, ticket); tx.finish(); }
    Pool::Ticket fresh;
    Pool::Handle second;
    if (!pool.acquire(1, 0, fresh, second)) throw std::runtime_error("acquire refused");
    { Transaction tx(pool, fresh); tx.finish(); }
    // Two owners at the full conversation length are exactly what 524288 physical cells buys: 65536 pages each.
    if (!pool.grow(second, Pool::conversation_cells, ticket)) throw std::runtime_error("grow refused");
    { Transaction tx(pool, ticket); tx.finish(); }
    check(pool.free_pages() == 0, "two owners at 262144 cells take the whole pool");
    Pool::Handle third;
    if (!pool.acquire(2, 0, fresh, third)) throw std::runtime_error("acquire refused");
    { Transaction tx(pool, fresh); tx.finish(); }
    Pool::Ticket too_far;
    check(!pool.grow(third, 4, too_far), "a third owner cannot be given cells the pool no longer has");
    check(pool.committed_pages(third) == 0 && pool.free_pages() == 0,
          "a refused grow leaves the ledger where it was and takes no page");
}

} // namespace

int main() {
    try {
        defective_order();
        fixed_order();
        ledger_constants();
    } catch (const std::exception& e) {
        std::printf("orin_shared_mtp_prefill_ledger_test: the replay itself failed: %s\n", e.what());
        return 1;
    }
    if (failures) {
        std::printf("orin_shared_mtp_prefill_ledger_test: %d ledger checks failed\n", failures);
        return 1;
    }
    std::printf("orin_shared_mtp_prefill_ledger_test: fencing a chunk before its rows run leaves the ledger ahead of "
                "the prompt cursor by the chunk (the board's refusal); publishing the map, running the rows, then "
                "fencing keeps ledger, written cells and cursor equal across five batches, accepted and rejected "
                "drafts, a cancellation and its pages, and page rounding (physical_cells=%u per_owner=%u block=%u)\n",
                Pool::physical_cells, Pool::conversation_cells, Pool::block_cells);
    return 0;
}
