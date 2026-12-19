// Speculative-suffix reclamation, replayed on the real shared-KV ledger with no CUDA toolkit and no GPU.
// Candidate aac05ab88 got further on the Orin than its predecessor - the prompt units completed, a batch window was
// captured over the verifier, and a wave ran - and then the process stopped with the four-slot map transaction's own
// guard and nothing else:
//
//     strata verify: captured the batch window over slots 0,0
//     strata: four-slot probe fatal: bad logical checkpoint suffix
//
// That guard is `MapTransaction::clear_suffix` in orin_four_slot_cuda.hpp:
//
//     if (done_ || kept_pages >= old_pages || staging.size() < old_pages) fail("bad logical checkpoint suffix");
//
// A rejected draft is a *cell* contraction: the wave maps current + draft (two cells), runs both rows, and keeps one.
// The pool happily accepts that - `checkpoint_restore` works in cells and its fence publishes them - but a suffix is a
// *page* reclaim, and when the accepted prefix still ends inside the page the rejected cell was written in, the page
// count does not change.  The adapter asked for a suffix anyway, `clear_suffix` refused, and because that happens
// after the transaction was submitted the refusal poisons the ledger and stops the process (MapTransaction::fail ->
// pool_.device_failure + four::failstop), with no counts in the message.  How often it happened is pure arithmetic:
// any committed cell count that leaves two or more cells in the last page.
//
// The fixture below restates that guard so the test can show both the defective rule (always clear a suffix) and the
// fixed rule (clear a suffix only when a page is actually released) against the same pool state.  The restatement is
// pinned to the header's text by tools/check_orin_sampled_mtp_prefill_order.py.  What this proves is ledger and page
// arithmetic; what it cannot prove is the CUDA map write itself, which tokens a wave accepts, or anything about a GPU.
#include "strata/core/orin_shared_kv_pool.hpp"

#include <cstdint>
#include <cstdio>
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

uint32_t pages_of(uint32_t cells) { return cells / Pool::block_cells + (cells % Pool::block_cells != 0); }

// orin_four_slot_cuda.hpp, MapTransaction::clear_suffix, restated: a suffix must shrink the logical page count, and
// the staging map must be wide enough to describe the old span.  Everything else in that function is the device copy.
bool clear_suffix_refuses(uint32_t kept_pages, uint32_t old_pages, size_t staging_pages) {
    return kept_pages >= old_pages || staging_pages < old_pages;
}

// One map transaction, as the adapter runs one: acknowledge, submit, optionally clear the suffix, then exactly one of
// fence or failure.  A failure after submission is process-fatal in the engine; here it is reported and the pool is
// poisoned, which is what the engine's own ledger does in the same situation.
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
    void finish() {
        if (!pool.fence_success(ticket)) throw std::runtime_error("completion fence refused");
        done = true;
    }
    ~Transaction() { if (!done) pool.device_failure(ticket); }
};

Pool::Handle acquire(Pool& pool, uint32_t slot) {
    Pool::Ticket ticket;
    Pool::Handle handle;
    if (!pool.acquire(slot, 0, ticket, handle)) throw std::runtime_error("acquire refused");
    Transaction tx(pool, ticket);
    tx.finish();
    return handle;
}

void commit_cells(Pool& pool, Pool::Handle handle, uint32_t cells) {
    Pool::Ticket ticket;
    if (!pool.grow(handle, cells, ticket)) throw std::runtime_error("grow refused");
    Transaction tx(pool, ticket);
    tx.finish();
}

// The two rules the adapter can have for a wave that mapped current + draft and kept only the current row.
// `always_clear` is candidate aac05ab88's rule; `only_when_a_page_frees` is the rule that replaces it.
enum class Rule { always_clear, only_when_a_page_frees };

struct Contraction {
    bool stopped = false;         // clear_suffix refused and the ledger was poisoned, as on the board
    uint32_t kept_pages = 0;
    uint32_t released_pages = 0;
    uint32_t cells_after = 0;
};

Contraction contract(Pool& pool, Pool::Handle handle, uint32_t kept_cells, Rule rule) {
    const uint32_t old_cells = pool.cells(handle);
    const uint32_t old_pages = pages_of(old_cells), kept_pages = pages_of(kept_cells);
    Contraction out;
    out.kept_pages = kept_pages;
    const bool suffix_requested = rule == Rule::always_clear || kept_pages < old_pages;
    Pool::Ticket ticket;
    if (kept_cells == 0 || kept_cells >= old_cells) {
        out.stopped = true;   // the pool itself has no contraction here: zero is a release, growth is not a contraction
        return out;
    }
    if (!pool.checkpoint_restore(handle, kept_cells, ticket)) { out.stopped = true; return out; }
    Transaction tx(pool, ticket);
    if (suffix_requested && clear_suffix_refuses(pool.pending_pages(ticket), old_pages, pool.physical_page_count())) {
        out.stopped = true;   // MapTransaction::fail: pool_.device_failure(ticket) then four::failstop
        return out;           // the destructor poisons, exactly as the engine's transaction does
    }
    tx.finish();
    out.cells_after = pool.cells(handle);
    out.released_pages = old_pages - pool.committed_pages(handle);
    return out;
}

void the_boards_shape() {
    std::printf("the shape the Orin reached (a wave mapped current + draft, the draft was rejected):\n");
    Pool pool;
    Pool::Handle owner = acquire(pool, 0);
    commit_cells(pool, owner, 42);                       // a prompt whose accepted length leaves 2 cells in the last page
    commit_cells(pool, owner, 44);                       // the wave: current + draft mapped and fenced before the rows
    std::printf("  prompt cells=42 pages=%u, wave committed cells=44 pages=%u\n", pages_of(42), pages_of(44));
    Contraction defective = contract(pool, owner, 43, Rule::always_clear);
    std::printf("  rule 'always clear a suffix': kept_pages=%u old_pages=%u -> %s; pool poisoned=%d\n",
                defective.kept_pages, pages_of(44), defective.stopped ? "bad logical checkpoint suffix" : "accepted",
                (int) pool.poisoned());
    check(defective.stopped && pool.poisoned(),
          "the old rule asks clear_suffix for a suffix when no page is released, which poisons the ledger and stops the process");

    Pool fixed_pool;
    Pool::Handle same = acquire(fixed_pool, 0);
    commit_cells(fixed_pool, same, 42);
    commit_cells(fixed_pool, same, 44);
    const uint32_t free_before = fixed_pool.free_pages();
    Contraction fixed = contract(fixed_pool, same, 43, Rule::only_when_a_page_frees);
    std::printf("  rule 'clear a suffix only when a page is released': stopped=%d cells_after=%u pages_after=%u "
                "pages_released=%u pool_free change=%d\n",
                (int) fixed.stopped, fixed.cells_after, pages_of(fixed.cells_after), fixed.released_pages,
                (int) (fixed_pool.free_pages() - free_before));
    check(!fixed.stopped && fixed.cells_after == 43 && fixed.released_pages == 0 && fixed_pool.free_pages() == free_before,
          "the ledger contracts to the accepted prefix and returns no page, because no page was ever released");
    check(!fixed_pool.poisoned(), "the wave's contraction fences cleanly instead of poisoning the ledger");

    // The alignment that was already fine: the rejected draft was the only cell in the last page.
    Pool boundary;
    Pool::Handle other = acquire(boundary, 1);
    commit_cells(boundary, other, 43);
    commit_cells(boundary, other, 45);
    const uint32_t before = boundary.free_pages();
    Contraction crossed = contract(boundary, other, 44, Rule::only_when_a_page_frees);
    std::printf("  the alignment that already worked: cells 45 (pages %u) -> 44 (pages %u) releases %u page, "
                "pool free +%d\n", pages_of(45), pages_of(44), crossed.released_pages,
                (int) (boundary.free_pages() - before));
    check(!crossed.stopped && crossed.released_pages == 1 && boundary.free_pages() == before + 1,
          "a contraction that empties the last page releases exactly that page");
}

void every_alignment() {
    std::printf("the arithmetic behind how often the board's stop happened (rejected draft, 4 cells per page):\n");
    for (uint32_t prompt = 40; prompt <= 47; ++prompt) {
        Pool pool;
        Pool::Handle owner = acquire(pool, 0);
        commit_cells(pool, owner, prompt);
        commit_cells(pool, owner, prompt + 2);           // current + draft
        Contraction defective = contract(pool, owner, prompt + 1, Rule::always_clear);
        Pool fixed_pool;
        Pool::Handle other = acquire(fixed_pool, 0);
        commit_cells(fixed_pool, other, prompt);
        commit_cells(fixed_pool, other, prompt + 2);
        Contraction fixed = contract(fixed_pool, other, prompt + 1, Rule::only_when_a_page_frees);
        std::printf("  prompt=%2u committed=%2u pages=%u accepted=%2u kept_pages=%u cells_in_last_page=%u -> old rule %s, "
                    "fixed rule %s (pages released %u)\n",
                    prompt, prompt + 2, pages_of(prompt + 2), prompt + 1, pages_of(prompt + 1),
                    (prompt + 2) % Pool::block_cells ? (prompt + 2) % Pool::block_cells : Pool::block_cells,
                    defective.stopped ? "stops the process" : "fine", fixed.stopped ? "STOPS" : "fine",
                    fixed.released_pages);
        check(!fixed.stopped && fixed.cells_after == prompt + 1, "the fixed rule contracts every alignment");
    }
}

void zero_cell_rollback() {
    std::printf("a wave that would roll an owner back to no cells at all:\n");
    Pool pool;
    Pool::Handle owner = acquire(pool, 0);
    commit_cells(pool, owner, 1);
    Pool::Ticket zero;
    check(!pool.checkpoint_restore(owner, 0, zero), "the pool has no contraction to zero cells - zero is a release");
    Pool::Ticket same;
    check(!pool.checkpoint_restore(owner, 1, same), "a contraction must be strictly smaller than the ledger");
    Pool::Ticket reset;
    Pool::Handle next;
    check(pool.reset(owner, reset, next), "returning an owner to no cells is a reset, which changes the handle");
    Transaction tx(pool, reset);
    tx.finish();
    check(pool.cells(next) == 0 && !pool.valid(owner), "the old handle is dead after a reset, so no lease can reuse it");
}

void isolation_and_fencing() {
    std::printf("owner isolation and fencing during a same-page contraction:\n");
    Pool pool;
    Pool::Handle a = acquire(pool, 0), b = acquire(pool, 1);
    commit_cells(pool, a, 41);
    commit_cells(pool, b, 60);
    const uint32_t b_cells = pool.cells(b), b_pages = pool.committed_pages(b), free_before = pool.free_pages();
    Pool::Ticket ticket;
    if (!pool.checkpoint_restore(a, 40, ticket)) throw std::runtime_error("contraction refused");
    check(pool.cells(a) == 0 && pool.committed_pages(a) == 0,
          "an open contraction publishes nothing: the ledger reads as no cells and no pages until its fence");
    check(pool.cells(b) == b_cells && pool.committed_pages(b) == b_pages, "the other owner is untouched while a transaction is open");
    Transaction tx(pool, ticket);
    tx.finish();
    check(pool.cells(a) == 40 && pool.committed_pages(a) == 10, "the fence publishes the contraction: 40 cells, 10 pages");
    check(pool.free_pages() == free_before + 1, "the page the rejected tail no longer needs returns to the pool once");
    check(pool.cells(b) == b_cells && pool.committed_pages(b) == b_pages, "the other owner's ledger and pages are unchanged");
    Pool::Ticket again;
    check(!pool.checkpoint_restore(a, 40, again), "a second contraction to the same count is refused, not repeated");

    // The same wave with a tail inside the last page: the ledger moves, the page count does not.
    commit_cells(pool, a, 43);
    const uint32_t free_after_growth = pool.free_pages();
    Contraction same_page = contract(pool, a, 42, Rule::only_when_a_page_frees);
    std::printf("  same-page contraction: cells 43 (pages %u) -> 42 (pages %u), released %u page, pool free change %d\n",
                pages_of(43), pages_of(42), same_page.released_pages, (int) (pool.free_pages() - free_after_growth));
    check(!same_page.stopped && pool.cells(a) == 42 && pool.committed_pages(a) == 11 && pool.free_pages() == free_after_growth,
          "a contraction inside the last partial page keeps the page owned and returns nothing to the pool");
    check(pool.cells(b) == b_cells && pool.committed_pages(b) == b_pages, "and still leaves the other owner's ledger alone");
}

} // namespace

int main() {
    try {
        the_boards_shape();
        every_alignment();
        zero_cell_rollback();
        isolation_and_fencing();
    } catch (const std::exception& e) {
        std::printf("orin_shared_mtp_suffix_test: the replay itself failed: %s\n", e.what());
        return 1;
    }
    if (failures) {
        std::printf("orin_shared_mtp_suffix_test: %d suffix checks failed\n", failures);
        return 1;
    }
    std::printf("orin_shared_mtp_suffix_test: a rejected draft is a cell contraction, and asking MapTransaction::clear_suffix "
                "for a suffix when the accepted prefix stays inside the last partial page (kept_pages == old_pages) is what "
                "poisoned the ledger and stopped candidate aac05ab88; clearing a suffix only when a page is actually "
                "released contracts every 4-cell alignment, releases exactly the page a fully rejected tail empties, keeps "
                "the other owner's pages untouched, fences cleanly, and leaves zero-cell rollback a release rather than a "
                "contraction (physical_cells=%u per_owner=%u block=%u)\n",
                Pool::physical_cells, Pool::conversation_cells, Pool::block_cells);
    return 0;
}
