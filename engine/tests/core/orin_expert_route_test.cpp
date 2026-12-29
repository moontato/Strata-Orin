// The expert route one sampled-MTP wave's target rows take, replayed on a machine with no CUDA toolkit and no GPU.
//
// WHY THIS FILE EXISTS.  Candidate b580e43f14 held its wave inside the batch window - the board's run recorded
//   adapter: wave rows ... rows=4 window_rows=8 window_limit=8 owner_rows=0:2,1:2 verifier_max_t=8 kernel_window_max=8
// and then refused deeper, at the verifier's own dispatch:
//   backend=adapter: verifier rows refused
//   reason=unexpected CPU expert dispatch in sampled-MTP target rows
// The rows fitted.  What did not fit was the route those rows' experts take.  The lane built its batch verifier with
// the verifier's default PCIe mode - 0, where the copy engine stages each expert group's blob into one of the
// verifier's kStagingBlobs (16) staging blobs - while the shared-KV route this qualification is built on puts every
// verifier it launches in mode 1 (direct: the grouped kernel reads the blob through its device alias, and no staging
// blob is consumed).  The qualified serialized route runs one row, so it routes at most 10 distinct experts per
// layer and never touched the 16 staging blobs; a wave of 4 rows over 2 owners routes up to 40, the plan could list
// only 16 of them, and the other 24 were computed by the host expert pool - which is exactly what the lane's
// CPU-dispatch guard refuses.  Under --expert-cache-zero (the profile this lane must launch with) every expert is a
// miss, so the staging blobs are the whole capacity of mode 0.
//
// WHAT THIS FILE PROVES.  The capacity rule strata::core::pcie_group_limit, on the plan structure the dispatch reads:
// which bound applies in each mode, and that a plan which does not ask gets exactly what the last release gave it.
// The gate expert_pool_dispatch_multi runs (the share the lane asks for, then one group per expert up to that bound)
// replayed over the board's wave and over 1..8 rows x 1..4 owners with repeated owners and mixed one-row/two-row
// groups: which experts reach the device as groups, which end up as CPU jobs, and why the fixed route leaves none.
// The lane's own numbers (one wave's rows x the experts a row routes) against that capacity.
//
// WHAT IT CANNOT PROVE.  No device runs here: no blob is copied, no grouped kernel is launched, no alias is resolved,
// and no token is computed - so nothing about GPU timings, numerics, or whether a blob really has a device alias on
// this card.  The gate below is a faithful replay of the branch, not the branch itself: the branch is in
// src/core/expert_source.cpp, and tools/check_orin_sampled_mtp_expert_route.py refuses a source in which the replay
// and the branch disagree in shape or in the bound they read.  The board's own witness
// (strata: sampled-MTP expert route witness: ... cpu_expert_entries=0) is the evidence that the route held.
#include "strata/core/expert_source.hpp"
#include "strata/core/sampled_mtp_batch.hpp"

#include <algorithm>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <string>
#include <vector>

using strata::core::GpuPlanSink;
namespace sampled = strata::core::sampled_mtp;

namespace {

int failures = 0;

void fail(const std::string& what) {
    std::fprintf(stderr, "FAIL: %s\n", what.c_str());
    ++failures;
}

void ok(const std::string& what) { std::printf("ok: %s\n", what.c_str()); }

void expect_eq(const std::string& what, long long got, long long want) {
    if (got == want) ok(what + " = " + std::to_string(got));
    else fail(what + ": got " + std::to_string(got) + ", want " + std::to_string(want));
}

// The geometry the Orin's UD-Q4_K_XL run presents: 256 experts a layer, 10 of them routed per row, 40 MoE layers,
// 4 owners, and - under --expert-cache-zero - no expert resident in the device's cache.
constexpr int kExperts = 10;
constexpr int kOwners = 4;
constexpr int kStagingBlobs = 16;   // Verifier::kStagingBlobs, the blobs mode 0 and mode 2 stage a group into

// A plan's group arrays, sized as Verifier::set_plan_slot sizes them (cap = max_t * experts a row routes), so the
// caps pcie_group_limit reads are the caps a real window has.
GpuPlanSink make_plan(int mode, int64_t max_t, int64_t group_cap_request) {
    GpuPlanSink P;
    P.pcie_mode = mode;
    P.cap = max_t * kExperts;
    P.staging_cap = kStagingBlobs;   // Verifier::kStagingBlobs, the blobs one window carves out
    P.pcie_group_cap = group_cap_request;
    return P;
}

// The dispatch's gate, as src/core/expert_source.cpp runs it for one window-layer: the distinct experts in routing
// order; the misses (here: every expert, the cache is empty); the share the lane asked for (`pcie_num`/256 of the
// misses, with the adaptive-fetch picker off because it needs mode 2); then one group per expert while the window's
// group list has room, the blob reaching the device by staging slot (mode 0), by device alias (modes 1 and 2), or not
// at all (`aliased` false) - and everything left over computed by the host pool, which is what `multi_entries` counts
// and what the lane's guard refuses.
struct RouteSplit {
    int groups = 0;        // expert groups the window hands the device (GpuPlanSink::counts[2])
    int cpu_experts = 0;   // distinct experts the host pool computes (each one raises multi_entries)
    int no_group = 0;      // misses the group list could not hold (ExpertDispatch::miss_no_group)
    int no_alias = 0;      // misses whose blob could not reach the device (ExpertDispatch::miss_no_alias)
    int64_t limit = 0;     // the bound the dispatch applied
};

RouteSplit split_window(const std::vector<int32_t>& ids, int n_tok, const GpuPlanSink& P, int pcie_num,
                        bool aliased = true) {
    RouteSplit r;
    r.limit = strata::core::pcie_group_limit(P);
    std::vector<int32_t> distinct;
    for (const int32_t e : ids)
        if (std::find(distinct.begin(), distinct.end(), e) == distinct.end()) distinct.push_back(e);
    const int nmiss = (int) distinct.size();   // an empty cache: every distinct expert is a miss
    const bool pcie_ok = pcie_num > 0;
    const int m = pcie_ok ? std::min(nmiss, (int) (((int64_t) nmiss * pcie_num) >> 8)) : 0;
    const bool fetch_on = P.pcie_mode == 2;    // ExpertDispatch::fetch_can: pcie_mode 2 and a VRAM slot to admit into
    int miss_rank = 0, fetches = 0;
    for (int q = 0; q < nmiss; ++q) {
        const bool in_share = fetch_on ? false : miss_rank >= nmiss - m;
        if (in_share && fetches < r.limit) {
            if (aliased) ++fetches;
            else ++r.no_alias;
        } else if (in_share) {
            ++r.no_group;
        }
        ++miss_rank;
    }
    r.groups = fetches;
    r.cpu_experts = nmiss - fetches;   // every miss the window did not list as a group is computed by the pool
    return r;
}

// One owner's rows in one wave: its current token, plus its draft when one is pending (sampled::make_plan's rule).
sampled::OwnerInput owner_input(uint32_t slot, bool has_draft, uint32_t remaining) {
    sampled::OwnerInput in;
    in.slot = slot;
    in.generation = 1 + slot;
    in.position = 34 + 2 * slot;
    in.current = (int32_t) (100 + slot);
    in.draft = has_draft ? (int32_t) (200 + slot) : -1;
    in.remaining = remaining;
    in.seed = 0x9e3779b97f4a7c15ull + slot;
    in.has_draft = has_draft;
    return in;
}

// The expert ids a wave's rows route: each row routes `kExperts` distinct-of-its-own ids, rows sharing an owner
// overlapping by half (adjacent tokens route largely the same experts), different owners not overlapping.
std::vector<int32_t> wave_ids(const std::vector<sampled::Row>& rows, int overlap) {
    std::vector<int32_t> ids;
    int expert = 0;
    int owner_first = 0, owner_seen = 0;
    uint32_t last_slot = UINT32_MAX;
    for (const auto& row : rows) {
        if (row.slot != last_slot) { last_slot = row.slot; owner_first = expert; owner_seen = 0; }
        const int reuse = std::min(overlap, owner_seen);
        for (int j = 0; j < reuse; ++j) ids.push_back(owner_first + j);
        for (int j = reuse; j < kExperts; ++j) { ids.push_back(expert++); ++owner_seen; }
    }
    return ids;
}

// 1. The capacity rule, on the caps a real window has.
void group_limit_is_the_modes_own_capacity() {
    // A plan that does not ask: the staging blobs, in every mode - what every lane that says nothing gets.
    for (int mode = 0; mode <= 2; ++mode) {
        const GpuPlanSink P = make_plan(mode, 8, 0);
        expect_eq("no request, mode " + std::to_string(mode) + " keeps its staging blobs",
                  strata::core::pcie_group_limit(P), kStagingBlobs);
    }
    // Direct mode with the lane's request: the request binds, because no staging blob is consumed.
    expect_eq("direct mode holds the groups one wave routes",
              strata::core::pcie_group_limit(make_plan(1, 8, 8 * kExperts)), 8 * kExperts);
    // A mode that stages a blob per group ignores the request: the blobs are the capacity there.
    expect_eq("staged mode ignores a request it cannot serve",
              strata::core::pcie_group_limit(make_plan(0, 8, 8 * kExperts)), kStagingBlobs);
    expect_eq("copy-kernel mode ignores a request it cannot serve",
              strata::core::pcie_group_limit(make_plan(2, 8, 8 * kExperts)), kStagingBlobs);
    // The plan's own arrays bind a request wider than its groups (a group holds at least one entry).
    {
        GpuPlanSink P = make_plan(1, 1, 8 * kExperts);   // cap = 1 * 10
        expect_eq("a request wider than the plan's groups is capped by the plan",
                  strata::core::pcie_group_limit(P), P.cap);
    }
    // The dispatch's group tables bind everything wider, and a request never exceeds them.
    {
        GpuPlanSink P = make_plan(1, 64, 100000);
        P.cap = 64 * kExperts;
        expect_eq("a request the group tables cannot index is capped by them",
                  strata::core::pcie_group_limit(P), (long long) strata::core::kMaxPcieGroups);
    }
    // Degenerate inputs stay safe: a negative request or a plan without capacity gives no groups, not a negative bound.
    {
        GpuPlanSink P = make_plan(1, 8, -5);
        expect_eq("a negative request is no request", strata::core::pcie_group_limit(P), kStagingBlobs);
        P = make_plan(1, 8, 40);
        P.staging_cap = 0;
        P.cap = 0;
        expect_eq("a plan without group arrays holds no groups", strata::core::pcie_group_limit(P), 0);
    }
    // The wave this lane builds fits its own tables: 8 rows x 10 experts, inside kMaxPcieGroups.
    if ((int64_t) sampled::kOwnerWaveRows * kOwners * kExperts > strata::core::kMaxPcieGroups)
        fail("one wave's expert groups exceed the dispatch's group tables");
    else
        ok("one wave's expert groups (" + std::to_string(sampled::kOwnerWaveRows * kOwners * kExperts) +
           ") fit the dispatch's group tables (" + std::to_string(strata::core::kMaxPcieGroups) + ")");
}

// 2. The board's wave, under the route it ran on and under the route the shared route uses.
void the_wave_that_refused_on_the_board() {
    std::vector<sampled::OwnerInput> inputs = {owner_input(0, true, 8), owner_input(1, true, 8)};
    sampled::Plan plan;
    sampled::Error err = sampled::Error::none;
    if (!sampled::make_plan(inputs.data(), inputs.size(), 106299, sampled::wave_row_capacity(kOwners), nullptr, 0,
                            plan, err)) { fail("the board's wave (2 owners, a draft each) was refused as a plan"); return; }
    if (plan.rows.size() != 4) { fail("the board's wave should hold 4 rows, got " + std::to_string(plan.rows.size())); return; }
    const auto ids = wave_ids(plan.rows, 5);
    const int distinct = (int) [&] { std::vector<int32_t> d; for (int32_t e : ids) if (std::find(d.begin(), d.end(), e) == d.end()) d.push_back(e); return (int) d.size(); }();
    expect_eq("the board's wave routes 4 rows", (long long) plan.rows.size(), 4);
    expect_eq("with half of each owner's experts shared, 4 rows route distinct experts", distinct, 4 * kExperts - 2 * 5);

    // The route the candidate ran: mode 0 (the copy engine), no request, 16 staging blobs.
    const RouteSplit old_route = split_window(ids, (int) plan.rows.size(), make_plan(0, 8, 0), 256);
    expect_eq("mode 0 lists its 16 staging blobs as groups", old_route.groups, kStagingBlobs);
    expect_eq("mode 0 leaves the rest to the host pool, which is the refusal", old_route.cpu_experts,
              (int64_t) distinct - kStagingBlobs);
    expect_eq("and says so: the group list was full, no blob was unreachable", old_route.no_group,
              (int64_t) distinct - kStagingBlobs);
    if (old_route.cpu_experts == 0) fail("the replay did not reproduce the CPU share the board refused");
    else ok("the refusal is reproduced: " + std::to_string(old_route.cpu_experts) +
            " routed experts could only be computed by the CPU");

    // The route the shared-KV route uses, with the lane stating its wave: mode 1 (direct reads), no staging blob.
    const RouteSplit fixed_route = split_window(ids, (int) plan.rows.size(), make_plan(1, 8, 8 * kExperts), 256);
    expect_eq("direct mode lists every expert the wave routes", fixed_route.groups, distinct);
    expect_eq("so the CPU computes none, and the guard stays", fixed_route.cpu_experts, 0);
    expect_eq("with nothing left out for want of a group", fixed_route.no_group, 0);
}

// 3. One to eight rows, one to four owners, mixed one-row/two-row groups, and a batch line that repeats an owner id.
void every_wave_shape_reaches_the_device() {
    const size_t kWaveRows = sampled::wave_row_capacity(kOwners);   // 2 rows x 4 owners = 8
    int checked = 0;
    for (int owners = 1; owners <= kOwners; ++owners) {
        for (int draft_owners = 0; draft_owners <= owners; ++draft_owners) {
            std::vector<sampled::OwnerInput> inputs;
            for (int o = 0; o < owners; ++o) inputs.push_back(owner_input((uint32_t) o, o < draft_owners, 8));
            sampled::Plan plan;
            sampled::Error err = sampled::Error::none;
            if (!sampled::make_plan(inputs.data(), inputs.size(), 106299, kWaveRows, nullptr, 0, plan, err)) {
                fail("a wave of " + std::to_string(owners) + " owners (" + std::to_string(draft_owners) +
                     " with a draft) was refused as a plan");
                continue;
            }
            const int rows = (int) plan.rows.size();
            if (rows < 1 || rows > (int) kWaveRows) {
                fail("a wave of " + std::to_string(rows) + " rows is outside the lane's contract");
                continue;
            }
            // One group per owner, one or two rows in it: an owner never appears twice in one wave, so a batch line
            // that repeats an id is a protocol error the contract refuses (owner isolation, not a routing detail).
            int groups_with_draft = 0;
            for (const auto& group : plan.groups) if (group.count == 2) ++groups_with_draft;
            if (groups_with_draft != draft_owners) {
                fail("the wave held " + std::to_string(groups_with_draft) + " draft groups, want " +
                     std::to_string(draft_owners));
                continue;
            }
            const GpuPlanSink P = make_plan(1, (int64_t) kWaveRows, (int64_t) kWaveRows * kExperts);
            for (const int overlap : {0, 3, 5, 10}) {
                const auto ids = wave_ids(plan.rows, overlap);
                std::vector<int32_t> d;
                for (int32_t e : ids) if (std::find(d.begin(), d.end(), e) == d.end()) d.push_back(e);
                const RouteSplit r = split_window(ids, rows, P, 256);
                if (r.groups != (int) d.size() || r.cpu_experts != 0) {
                    fail("a wave of " + std::to_string(rows) + " rows routing " + std::to_string(d.size()) +
                         " distinct experts left " + std::to_string(r.cpu_experts) + " to the CPU");
                    continue;
                }
                ++checked;
            }
        }
    }
    ok("every wave shape 1..8 rows over 1..4 owners with mixed drafts reached the device: " +
       std::to_string(checked) + " routings");

    // A batch line that names one owner twice is refused before any row is built.
    {
        const std::vector<sampled::OwnerInput> inputs = {owner_input(0, true, 8), owner_input(0, false, 8)};
        sampled::Plan plan;
        sampled::Error err = sampled::Error::none;
        if (sampled::make_plan(inputs.data(), inputs.size(), 106299, kWaveRows, nullptr, 0, plan, err) ||
            err != sampled::Error::duplicate_slot)
            fail("a wave naming the same owner twice was not refused as duplicate_slot");
        else
            ok("a wave naming the same owner twice is refused (owner isolation held)");
    }

    // A route narrower than the wave is where the refusal comes from: the widest wave over the 16 staging blobs.
    const GpuPlanSink narrow = make_plan(0, (int64_t) kWaveRows, 0);
    std::vector<sampled::OwnerInput> inputs;
    for (int o = 0; o < kOwners; ++o) inputs.push_back(owner_input((uint32_t) o, true, 8));
    sampled::Plan plan;
    sampled::Error err = sampled::Error::none;
    if (sampled::make_plan(inputs.data(), inputs.size(), 106299, kWaveRows, nullptr, 0, plan, err)) {
        const RouteSplit r = split_window(wave_ids(plan.rows, 0), (int) plan.rows.size(), narrow, 256);
        expect_eq("a full wave (8 rows, 80 experts) over 16 staging blobs leaves the rest to the CPU",
                  r.cpu_experts, (int) kWaveRows * kExperts - kStagingBlobs);
        if (split_window(wave_ids(plan.rows, 0), (int) plan.rows.size(),
                         make_plan(1, (int64_t) kWaveRows, (int64_t) kWaveRows * kExperts), 256).cpu_experts != 0)
            fail("a full wave on the direct route still left a CPU share");
        else ok("a full wave (8 rows, 80 experts) on the direct route leaves none");
    } else fail("the full wave was refused as a plan");
}

// 4. A blob the device cannot reach is a different failure, and the counts keep them apart.
void a_blob_without_a_device_alias_is_named_as_one() {
    std::vector<sampled::OwnerInput> inputs = {owner_input(0, true, 8), owner_input(1, true, 8)};
    sampled::Plan plan;
    sampled::Error err = sampled::Error::none;
    if (!sampled::make_plan(inputs.data(), inputs.size(), 106299, sampled::wave_row_capacity(kOwners),
                            nullptr, 0, plan, err)) {
        fail("the alias wave was refused as a plan"); return;
    }
    const auto ids = wave_ids(plan.rows, 5);
    const RouteSplit r = split_window(ids, (int) plan.rows.size(), make_plan(1, 8, 8 * kExperts), 256, false);    if (r.no_alias == 0) fail("a route with no device alias reported no unaliased miss");
    else ok("an unreachable blob is counted as an unaliased miss (" + std::to_string(r.no_alias) +
            "), not as a full group list (" + std::to_string(r.no_group) + ")");
}

} // namespace

int main() {
    group_limit_is_the_modes_own_capacity();
    the_wave_that_refused_on_the_board();
    every_wave_shape_reaches_the_device();
    a_blob_without_a_device_alias_is_named_as_one();
    if (failures) {
        std::fprintf(stderr, "orin_expert_route_test: %d failure(s)\n", failures);
        return 1;
    }
    std::printf("orin_expert_route_test: the expert route one sampled-MTP wave routes, its capacity rule, and the "
                "refusal it caused, replayed on the host\n");
    return 0;
}
