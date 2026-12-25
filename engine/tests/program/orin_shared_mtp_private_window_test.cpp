// The four-slot probe's phase windows must charge every byte exactly once (no GPU).
//
// On the Orin, candidate 533901b fail-stopped at startup with "four-slot probe fatal: backend allowance exceeded at
// private".  The owner-private MTP states were charged over the reads that bracket them, and the private PLE/host
// phase was then charged from the pre-execution read to the read taken after those same MTP allocations, so the same
// 1,225,424,896 device bytes were spent against the conserved backend allowance twice.  This test replays the board's
// own readings through the probe's real BackendSpend: the window the candidate used must be refused, the windows that
// bracket each phase's own allocations must pass, and a phase that genuinely overspends must still be refused.
//
// Every number below is the board's evidence-20261218T075117Z/candidate-run.log (Jetson AGX Orin, CUDA 13.2, the run
// that failed): the "four-slot memory" reads, the "four-slot spend" lines, and their prices.
#include <algorithm>
#include <cstdint>
#include <cstdio>
#include <cstdlib>

#include "strata/core/orin_shared_kv_pool.hpp"
#include "strata/program/orin_two_owner_probe.hpp"

namespace two = strata::program::orin_two_owner;
namespace kv = strata::core;

#define check(condition) do { if (!(condition)) { std::fprintf(stderr, "FAIL %s:%d: %s\n", __FILE__, __LINE__, #condition); std::abort(); } } while (0)

namespace {

// "before execution", "before owner-private MTP states", "after owner-private MTP states", and
// "after private PLE and host state", in that order; each pair is (host MemAvailable, device free).
constexpr uint64_t kStartHost = 28948242432ull, kStartDevice = 28859408384ull;
constexpr uint64_t kBeforeMtpHost = 28946178048ull, kBeforeMtpDevice = 28857344000ull;
constexpr uint64_t kAfterMtpHost = 27728162816ull, kAfterMtpDevice = 27631919104ull;
constexpr uint64_t kPrivateDoneHost = 27727093760ull, kPrivateDoneDevice = 27631489024ull;

// The prices that board charged: private_budget (32 MiB of host state plus each non-default owner's PLE pair) and the
// owner-private MTP load budget (three MTP K/V states, each drafter's reserve, and the residual rows).
constexpr uint64_t kPrivatePrice = 46161920ull;
constexpr uint64_t kMtpPrice = 4521339344ull;

// The drops that log printed for each window, so a change to the reads is noticed rather than assumed.
constexpr uint64_t kMtpHostDrop = 1218015232ull, kMtpDeviceDrop = 1225424896ull;
constexpr uint64_t kWideHostDrop = 1221148672ull, kWideDeviceDrop = 1227919360ull;

uint64_t drop(uint64_t before, uint64_t after) { return before > after ? before - after : 0; }

void guards_that_must_not_move() {
    // The conserved backend allowance and the shared pool's capacity are guards, not tuning knobs: this fix is a
    // window correction, not a wider allowance.  The pool's cell count is pinned here at the value the source carries
    // today; it was 524288 when the board readings below (kMtpHostDrop and friends) were taken, and it was widened to
    // 1048576 - four leases of 262144 cells, nothing shared - by a later commit that those readings do not cover.
    // Re-running this replay on a board with the wider pool is owed before any of its numbers are quoted again.
    check(two::kBackendAllowance == (256ull << 20));
    check(two::kTotalBackendAllowance == 4ull * two::kBackendAllowance);
    check(two::BackendSpend{}.remaining == two::kTotalBackendAllowance);
    check(kv::OrinSharedKvPool::slot_count == 4u);
    check(kv::OrinSharedKvPool::physical_cells == 1048576u);
    check(kv::OrinSharedKvPool::conversation_cells == 262144u);
    check(kv::OrinSharedKvPool::block_cells == 4u);
}

// What candidate 533901b did: the MTP states charged over their own window, then the private phase charged from the
// pre-execution read to the read taken after those MTP allocations.  That is the board's "EXCEEDED" line.
void the_double_window_is_refused() {
    two::BackendSpend backend;
    check(drop(kBeforeMtpHost, kAfterMtpHost) == kMtpHostDrop);
    check(drop(kBeforeMtpDevice, kAfterMtpDevice) == kMtpDeviceDrop);
    check(backend.charge(kBeforeMtpHost, kAfterMtpHost, kBeforeMtpDevice, kAfterMtpDevice, kMtpPrice));
    check(backend.remaining == two::kTotalBackendAllowance);        // the MTP phase fits its own price
    check(drop(kStartHost, kPrivateDoneHost) == kWideHostDrop);     // the board's "private" host_drop
    check(drop(kStartDevice, kPrivateDoneDevice) == kWideDeviceDrop);
    // The wide window is exactly the private allocations plus the MTP allocations plus what the backend finished
    // after them: the MTP bytes appear in it even though the charge above already spent them.
    check(kWideDeviceDrop == drop(kStartDevice, kBeforeMtpDevice) + kMtpDeviceDrop + drop(kAfterMtpDevice, kPrivateDoneDevice));
    const uint64_t remaining_before = backend.remaining;
    check(!backend.charge(kStartHost, kPrivateDoneHost, kStartDevice, kPrivateDoneDevice, kPrivatePrice));
    check(backend.remaining == remaining_before);                   // a refused charge spends nothing
    const uint64_t excess = kWideDeviceDrop - kPrivatePrice;
    check(excess == 1181757440ull);
    check(excess > backend.remaining);                              // more than the whole allowance is left
    std::printf("ok: the candidate's private window (pre-execution read to post-MTP read) is refused: "
                "observed=%llu priced=%llu excess=%llu remaining=%llu\n",
                (unsigned long long) kWideDeviceDrop, (unsigned long long) kPrivatePrice,
                (unsigned long long) excess, (unsigned long long) backend.remaining);
}

// What the probe must do: charge each phase over the reads that bracket only its own allocations, and price the
// backend work that finishes after the MTP allocations as its own window so nothing in between is uncharged.
void bracketing_windows_are_accepted() {
    two::BackendSpend backend;
    const uint64_t private_observed = std::max(drop(kStartHost, kBeforeMtpHost), drop(kStartDevice, kBeforeMtpDevice));
    check(private_observed == 2064384ull);
    check(private_observed < kPrivatePrice);
    check(backend.charge(kStartHost, kBeforeMtpHost, kStartDevice, kBeforeMtpDevice, kPrivatePrice));
    check(backend.remaining == two::kTotalBackendAllowance);
    check(backend.charge(kBeforeMtpHost, kAfterMtpHost, kBeforeMtpDevice, kAfterMtpDevice, kMtpPrice));
    check(backend.remaining == two::kTotalBackendAllowance);
    const uint64_t tail_observed = std::max(drop(kAfterMtpHost, kPrivateDoneHost), drop(kAfterMtpDevice, kPrivateDoneDevice));
    check(tail_observed == 1069056ull);
    check(backend.charge(kAfterMtpHost, kPrivateDoneHost, kAfterMtpDevice, kPrivateDoneDevice, 0));
    check(backend.remaining == two::kTotalBackendAllowance - tail_observed);
    // The three windows account for the whole span, and the span is what the probe's total check measures.
    check(private_observed + kMtpDeviceDrop + tail_observed >= kWideDeviceDrop);
    std::printf("ok: bracketing windows pass with the same board readings: private observed=%llu priced=%llu, "
                "MTP observed=%llu priced=%llu, backend tail observed=%llu, remaining=%llu\n",
                (unsigned long long) private_observed, (unsigned long long) kPrivatePrice,
                (unsigned long long) kMtpDeviceDrop, (unsigned long long) kMtpPrice,
                (unsigned long long) tail_observed, (unsigned long long) backend.remaining);
}

// The correction must not soften the guard: a private phase that really overspends is still refused, and a phase that
// fits spends exactly its own excess once.
void a_real_overspend_is_still_refused() {
    two::BackendSpend backend;
    const uint64_t overshoot = 1100ull << 20;                       // private work far beyond its 44 MiB price
    check(!backend.charge(kStartHost, kStartHost - overshoot, kStartDevice, kStartDevice - overshoot, kPrivatePrice));
    check(backend.remaining == two::kTotalBackendAllowance);
    two::BackendSpend small;
    const uint64_t modest = 300ull << 20;                           // 300 MiB of unpriced backend work in one phase
    check(small.charge(kStartHost, kStartHost - 2064384, kStartDevice, kStartDevice - modest, kPrivatePrice));
    check(small.remaining == two::kTotalBackendAllowance - (modest - kPrivatePrice));
    check(!small.charge(kStartHost, kStartHost, kStartDevice, kStartDevice - (small.remaining + 1), 0));
    check(small.remaining == two::kTotalBackendAllowance - (modest - kPrivatePrice));
    std::printf("ok: a private overspend of %llu bytes over its price is refused, and a phase that fits spends "
                "exactly its own excess once\n", (unsigned long long) overshoot);
}

} // namespace

int main() {
    guards_that_must_not_move();
    the_double_window_is_refused();
    bracketing_windows_are_accepted();
    a_real_overspend_is_still_refused();
    std::printf("orin_shared_mtp_private_window_test: every byte between the pre-execution read and the read after "
                "the private phase is charged once, a window that re-measures a charged phase is refused, and a phase "
                "that overspends is still refused (allowance=%llu physical_cells=%u)\n",
                (unsigned long long) two::kTotalBackendAllowance, kv::OrinSharedKvPool::physical_cells);
    return 0;
}
