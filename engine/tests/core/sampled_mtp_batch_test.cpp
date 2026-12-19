// Parallel sampled-MTP row, Philox, accepted-prefix, and owner-isolation contract (header-only; no GPU).
#include <algorithm>
#include <array>
#include <cstdio>
#include <string>
#include <vector>

#include "strata/core/batch_rows.hpp"
#include "strata/core/sampled_mtp_batch.hpp"
#include "strata/kernels/sampler.hpp"
#include "strata/kernels/window_limits.hpp"

using namespace strata::core::sampled_mtp;

static int failed = 0;
#define CHECK(x) do { if (!(x)) { std::fprintf(stderr, "FAIL %s:%d: %s\n", __FILE__, __LINE__, #x); ++failed; } } while (0)

static void planner_preserves_owner_rows_positions_and_seed() {
    const OwnerInput owners[] = {
        {1, 7, 40, 101, 102, 4, 0xabc, true},
        {3, 9, 90, 201, 202, 1, 0xdef, true}, // last output: no speculative row
    };
    Plan plan;
    Error error{};
    CHECK(make_plan(owners, 2, 32000, 8, nullptr, 0, plan, error));
    CHECK(error == Error::none && plan.groups.size() == 2 && plan.rows.size() == 3);
    CHECK(plan.groups[0].slot == 1 && plan.groups[0].generation == 7 && plan.groups[0].seed == 0xabc);
    CHECK(plan.groups[0].count == 2 && plan.groups[0].coupled_counter == 40);
    CHECK(plan.rows[0].slot == 1 && plan.rows[0].position == 40 && plan.rows[0].philox_counter == 40 && plan.rows[0].token == 101);
    CHECK(plan.rows[1].slot == 1 && plan.rows[1].position == 41 && plan.rows[1].philox_counter == 41 && plan.rows[1].token == 102);
    CHECK(plan.groups[1].slot == 3 && plan.groups[1].count == 1 && plan.groups[1].seed == 0xdef);
    CHECK(plan.rows[2].slot == 3 && plan.rows[2].generation == 9 && plan.rows[2].position == 90 && plan.rows[2].token == 201);
}

static void owner_validation_and_row_budget_are_atomic() {
    OwnerInput owners[] = {
        {0, 1, 10, 1, 2, 2, 1, true},
        {0, 2, 20, 3, 4, 2, 2, true},
    };
    Plan plan;
    Error error{};
    CHECK(!make_plan(owners, 2, 100, 8, nullptr, 0, plan, error) && error == Error::duplicate_slot);
    owners[1].slot = 1;
    owners[1].generation = 0;
    CHECK(!make_plan(owners, 2, 100, 8, nullptr, 0, plan, error) && error == Error::invalid_owner);
    owners[1].generation = 2;
    CHECK(!make_plan(owners, 2, 100, 3, nullptr, 0, plan, error) && error == Error::row_limit);
    CHECK(plan.rows.empty() && plan.groups.empty());
    CHECK(!make_plan(owners, 0, 100, 8, nullptr, 0, plan, error) && error == Error::owner_count);
    owners[0].position = -1;
    CHECK(!make_plan(owners, 1, 100, 8, nullptr, 0, plan, error) && error == Error::invalid_position);
    owners[0].position = 1;
    owners[0].current = 100;
    CHECK(!make_plan(owners, 1, 100, 8, nullptr, 0, plan, error) && error == Error::invalid_token);
}

static void sampled_match_accepts_and_mismatch_uses_target_sample() {
    const OwnerInput owners[] = {
        {0, 4, 100, 10, 11, 2, 0x100, true},
        {2, 8, 200, 20, 21, 3, 0x200, true},
    };
    Plan plan;
    Error error{};
    CHECK(make_plan(owners, 2, 1000, 8, nullptr, 0, plan, error));
    // Slot 0 accepts its coupled draft; slot 2 rejects and retains the target replacement as the next pending input.
    const int32_t target[] = {11, 12, 30, 31};
    std::vector<Result> result;
    CHECK(resolve(plan, target, 4, 1000, nullptr, 0, result, error));
    CHECK(result.size() == 2);
    CHECK(result[0].slot == 0 && result[0].generation == 4 && result[0].accepted_draft);
    CHECK(result[0].accepted_rows == 2 && result[0].emitted_count == 2);
    CHECK(result[0].emitted[0] == 10 && result[0].emitted[1] == 11 && result[0].next == 12);
    CHECK(result[0].committed_cells == 102 && result[0].done);
    CHECK(result[1].slot == 2 && result[1].generation == 8 && !result[1].accepted_draft);
    CHECK(result[1].accepted_rows == 1 && result[1].emitted_count == 1);
    CHECK(result[1].emitted[0] == 20 && result[1].emitted[1] == -1 && result[1].next == 30);
    CHECK(result[1].committed_cells == 201 && !result[1].done);
}

static void rejection_replacement_is_pending_until_the_next_wave_consumes_it() {
    const OwnerInput first_owner[] = {{1, 12, 100, 10, 11, 3, 0x1234, true}};
    Plan first_plan;
    Error error{};
    CHECK(make_plan(first_owner, 1, 100, 8, nullptr, 0, first_plan, error));
    const int32_t rejected_target[] = {12, 13};
    std::vector<Result> first_result;
    CHECK(resolve(first_plan, rejected_target, 2, 100, nullptr, 0, first_result, error));
    CHECK(first_result.size() == 1 && first_result[0].accepted_rows == 1 && first_result[0].emitted_count == 1);
    CHECK(first_result[0].emitted[0] == 10 && first_result[0].emitted[1] == -1 && first_result[0].next == 12);
    CHECK(first_result[0].committed_cells == 101 && first_result[0].committed_cells == 100 + first_result[0].emitted_count);

    const OwnerInput second_owner[] = {{1, 12, 101, first_result[0].next, 13, 2, 0x1234, true}};
    Plan second_plan;
    CHECK(make_plan(second_owner, 1, 100, 8, nullptr, 0, second_plan, error));
    const int32_t accepted_target[] = {13, 14};
    std::vector<Result> second_result;
    CHECK(resolve(second_plan, accepted_target, 2, 100, nullptr, 0, second_result, error));
    CHECK(second_result.size() == 1 && second_result[0].accepted_draft && second_result[0].emitted_count == 2);
    CHECK(second_result[0].emitted[0] == 12 && second_result[0].emitted[1] == 13 && second_result[0].next == 14);
    CHECK(second_result[0].committed_cells == 103 &&
          second_result[0].committed_cells == 100 + first_result[0].emitted_count + second_result[0].emitted_count);
}

static void owner_order_permutation_keeps_slot_local_results() {
    const OwnerInput forward[] = {
        {0, 11, 5, 10, 12, 3, 0x111, true},
        {3, 19, 8, 20, 22, 3, 0x333, true},
    };
    const OwnerInput reverse[] = {forward[1], forward[0]};
    Plan a, b;
    Error error{};
    CHECK(make_plan(forward, 2, 100, 8, nullptr, 0, a, error));
    CHECK(make_plan(reverse, 2, 100, 8, nullptr, 0, b, error));
    const int32_t picks_a[] = {12, 13, 23, 24};
    const int32_t picks_b[] = {23, 24, 12, 13};
    std::vector<Result> ra, rb;
    CHECK(resolve(a, picks_a, 4, 100, nullptr, 0, ra, error));
    CHECK(resolve(b, picks_b, 4, 100, nullptr, 0, rb, error));
    CHECK(ra.size() == 2 && rb.size() == 2);
    CHECK(ra[0].slot == 0 && rb[1].slot == 0 && ra[0].generation == rb[1].generation);
    CHECK(ra[0].next == rb[1].next && ra[0].accepted_rows == rb[1].accepted_rows);
    CHECK(ra[1].slot == 3 && rb[0].slot == 3 && ra[1].generation == rb[0].generation);
    CHECK(ra[1].next == rb[0].next && ra[1].accepted_rows == rb[0].accepted_rows);
    CHECK(a.groups[0].seed != a.groups[1].seed && b.groups[0].seed != b.groups[1].seed);
}

static void eos_and_output_limit_boundaries() {
    const int32_t eos[] = {2, 3};
    const OwnerInput owners[] = {
        {0, 1, 10, 2, 9, 5, 1, true},  // current is EOS: do not issue a draft row
        {1, 2, 20, 4, 3, 3, 2, true},  // accepted EOS draft terminates after it
        {2, 3, 30, 6, 7, 1, 3, true},  // remaining == 1: emit current only
        {3, 4, 40, 5, 6, 2, 4, true},  // rejected target EOS replacement remains pending for the next wave
    };
    Plan plan;
    Error error{};
    CHECK(make_plan(owners, 4, 100, 8, eos, 2, plan, error));
    CHECK(plan.rows.size() == 6 && plan.groups[0].count == 1 && plan.groups[1].count == 2 &&
          plan.groups[2].count == 1 && plan.groups[3].count == 2);
    const int32_t target[] = {5, 3, 6, 7, 2, 8};
    std::vector<Result> results;
    CHECK(resolve(plan, target, 6, 100, eos, 2, results, error));
    CHECK(results.size() == 4);
    CHECK(results[0].terminal && results[0].done && results[0].emitted_count == 1);
    CHECK(results[1].accepted_draft && results[1].terminal && results[1].done && results[1].emitted[1] == 3);
    CHECK(results[2].accepted_rows == 1 && results[2].done && results[2].emitted_count == 1);
    CHECK(!results[3].accepted_draft && !results[3].terminal && !results[3].done &&
          results[3].accepted_rows == 1 && results[3].emitted_count == 1 && results[3].emitted[0] == 5 &&
          results[3].emitted[1] == -1 && results[3].next == 2 && results[3].committed_cells == 41);
    const OwnerInput eos_pending[] = {{3, 4, 41, 2, -1, 1, 4, false}};
    Plan next_wave;
    CHECK(make_plan(eos_pending, 1, 100, 8, eos, 2, next_wave, error));
    const int32_t eos_sample[] = {7};
    std::vector<Result> terminal;
    CHECK(resolve(next_wave, eos_sample, 1, 100, eos, 2, terminal, error));
    CHECK(terminal.size() == 1 && terminal[0].terminal && terminal[0].done &&
          terminal[0].emitted_count == 1 && terminal[0].emitted[0] == 2 && terminal[0].next == 7);
}

static void malformed_plans_are_rejected_without_partial_results() {
    const OwnerInput owners[] = {{0, 5, 50, 10, 11, 2, 0x55, true}, {1, 6, 80, 20, 21, 2, 0x66, true}};
    Plan plan;
    Error error{};
    CHECK(make_plan(owners, 2, 100, 8, nullptr, 0, plan, error));
    const int32_t targets[] = {11, 12, 21, 22};
    std::vector<Result> result;
    plan.groups[1].first = 1; // overlaps owner 0's second row
    CHECK(!resolve(plan, targets, 4, 100, nullptr, 0, result, error) && error == Error::malformed_plan);
    CHECK(result.empty());
    CHECK(make_plan(owners, 2, 100, 8, nullptr, 0, plan, error));
    plan.rows.pop_back(); // an uncovered row must not be silently ignored
    CHECK(!resolve(plan, targets, 4, 100, nullptr, 0, result, error) && error == Error::malformed_plan);
    CHECK(result.empty());
}

static void malformed_samples_and_owner_penalties_fail_or_stay_isolated() {
    const OwnerInput owners[] = {
        {0, 5, 50, 10, 11, 2, 0x55, true},
        {1, 6, 80, 20, 21, 2, 0x66, true},
    };
    Plan plan;
    Error error{};
    CHECK(make_plan(owners, 2, 100, 8, nullptr, 0, plan, error));
    const int32_t bad_target[] = {100, 1, 2, 3};
    std::vector<Result> result;
    CHECK(!resolve(plan, bad_target, 4, 100, nullptr, 0, result, error) && error == Error::invalid_target);
    const int32_t bad_eos[] = {100};
    const int32_t valid_target[] = {11, 12, 21, 22};
    CHECK(!resolve(plan, valid_target, 4, 100, bad_eos, 1, result, error) && error == Error::invalid_token);

    // The batch sampler's history layout is one tail per physical owner plus the rows already fed for that owner.
    const int rows[] = {0, 0, 1};
    const int32_t tokens[] = {10, 11, 20};
    const int32_t tail0[] = {5}, tail1[] = {9};
    const int32_t* tails[] = {tail0, tail1};
    const int64_t tail_lengths[] = {1, 1};
    int32_t histories[3 * 4]{};
    strata::kernels::slot_penalty_rows(rows, tokens, 3, tails, tail_lengths, 4, histories);
    const int32_t expected[] = {-1, -1, 5, 10,  -1, 5, 10, 11,  -1, -1, 9, 20};
    for (size_t i = 0; i < 12; ++i) CHECK(histories[i] == expected[i]);
}

// How many rows one wave can ask for, and the window that has to hold them.  The Orin run of candidate 4aeced3a7
// reached a decode wave over two owners with a draft each, asked the verifier for four rows, and died inside
// stage_batch with "verify: batch rows out of range (init_slots)" because the window had been built with max_t = 2
// while the plan was built under 2 * four owners = 8.  Both sides of that disagreement are pinned here.
static void wave_rows_match_the_batch_window_the_engine_builds() {
    CHECK(kOwnerWaveRows == 2);
    CHECK(wave_row_capacity(1) == 2);
    CHECK(wave_row_capacity(2) == 4);
    CHECK(wave_row_capacity(3) == 6);
    CHECK(wave_row_capacity(4) == 8);
    // 8 rows is the narrow window: the width every 0.2.7 kernel is compiled for, and the width the shipped
    // --batch-mtp lane gives its verifier.  A wider window is not needed and is not taken.
    CHECK(wave_row_capacity(4) == (size_t) strata::kernels::kVerifyNarrowT);
    CHECK(wave_row_capacity(4) <= (size_t) strata::kernels::kWindowMaxT);
}

// One, two, three and four active owners, each with a draft pending: the wave is the owners' own row count, never
// more, and the cap is the same window for every count.
static void one_to_four_owners_each_take_their_own_rows() {
    OwnerInput owners[4] = {
        {0, 21, 100, 10, 11, 3, 0x0f0, true},
        {1, 22, 200, 20, 21, 3, 0x1f0, true},
        {2, 23, 300, 30, 31, 3, 0x2f0, true},
        {3, 24, 400, 40, 41, 3, 0x3f0, true},
    };
    for (size_t count = 1; count <= 4; ++count) {
        Plan plan;
        Error error{};
        CHECK(make_plan(owners, count, 1000, wave_row_capacity(4), nullptr, 0, plan, error));
        CHECK(error == Error::none && plan.groups.size() == count && plan.rows.size() == 2 * count);
        for (size_t g = 0; g < plan.groups.size(); ++g) {
            const auto& group = plan.groups[g];
            CHECK(group.count == kOwnerWaveRows && group.first == 2 * g);
            CHECK(plan.rows[group.first].slot == group.slot && plan.rows[group.first + 1].slot == group.slot);
            CHECK(plan.rows[group.first].local == 0 && plan.rows[group.first + 1].local == 1);
            CHECK(plan.rows[group.first + 1].position == plan.rows[group.first].position + 1);
            CHECK(plan.rows[group.first].philox_counter == (uint64_t) group.position &&
                  plan.rows[group.first + 1].philox_counter == (uint64_t) group.position + 1);
        }
        // ... and with no draft pending, the same owners take one row each.
        OwnerInput plain[4];
        for (size_t i = 0; i < 4; ++i) { plain[i] = owners[i]; plain[i].has_draft = false; plain[i].draft = -1; }
        Plan greedy;
        CHECK(make_plan(plain, count, 1000, wave_row_capacity(4), nullptr, 0, greedy, error));
        CHECK(greedy.rows.size() == count && greedy.groups.size() == count);
        for (const auto& group : greedy.groups) CHECK(group.count == 1);
    }
}

// The maximum speculative wave, and the window rule the batch verifier applies to it: four owners, two rows each,
// every owner's rows contiguous at consecutive positions.  Under the capacity candidate 4aeced3a7 built (2 rows) the
// same layout is refused; under the capacity it builds now (8) it is the layout the kernels are built for.
static void maximum_speculative_wave_against_the_window_rule() {
    const OwnerInput owners[4] = {
        {0, 21, 100, 10, 11, 3, 0x0f0, true},
        {1, 22, 200, 20, 21, 3, 0x1f0, true},
        {2, 23, 300, 30, 31, 3, 0x2f0, true},
        {3, 24, 400, 40, 41, 3, 0x3f0, true},
    };
    Plan plan;
    Error error{};
    CHECK(make_plan(owners, 4, 1000, wave_row_capacity(4), nullptr, 0, plan, error));
    CHECK(plan.rows.size() == 8);
    int rows[8];
    int64_t pos[8];
    for (size_t t = 0; t < plan.rows.size(); ++t) { rows[t] = (int) plan.rows[t].slot; pos[t] = plan.rows[t].position; }
    const int slots = 4;
    // What the failing candidate built: a two-row window.  The refusal is the board's, reproduced on a host.
    const char* too_narrow = strata::core::batch_rows_error(rows, 8, pos, slots, std::min(2, strata::kernels::kWindowMaxT), 0,
                                             false, strata::kernels::kVerifyNarrowT);
    CHECK(too_narrow != nullptr && std::string(too_narrow) == "verify: batch rows out of range (init_slots)");
    // What this candidate builds: a window for the whole wave.  No hand-off stage here (layers [0, 40)), so only the
    // window capacity binds.
    CHECK(strata::core::batch_rows_error(rows, 8, pos, slots, std::min(8, strata::kernels::kWindowMaxT), 0, false,
                          strata::kernels::kVerifyNarrowT) == nullptr);
    // A plan that would ask for more rows than the window holds is refused as a plan, before any row is asked for.
    CHECK(!make_plan(owners, 4, 1000, wave_row_capacity(4) - 1, nullptr, 0, plan, error) && error == Error::row_limit);
    CHECK(plan.rows.empty() && plan.groups.empty());
    // A slot's rows must stay contiguous: the same eight rows interleaved between owners is not a batch layout.
    const int shuffled[8] = {0, 1, 0, 1, 2, 3, 2, 3};
    CHECK(strata::core::batch_rows_error(shuffled, 8, pos, slots, 8, 0, false, strata::kernels::kVerifyNarrowT) != nullptr);
}

// Owners finish at different times in the same wave: the one that reaches its output limit takes one row and ends,
// the others keep speculating, and each owner's cells advance by the rows it accepted.
static void uneven_owner_completion_in_one_wave() {
    const OwnerInput owners[3] = {
        {0, 31, 100, 10, 11, 3, 0xaa, true},   // two outputs left after this wave: speculates
        {1, 32, 200, 20, 21, 1, 0xbb, true},   // its last output: no draft row
        {2, 33, 300, 30, 31, 2, 0xcc, true},   // exactly room for current + draft
    };
    Plan plan;
    Error error{};
    CHECK(make_plan(owners, 3, 1000, wave_row_capacity(4), nullptr, 0, plan, error));
    CHECK(plan.groups[0].count == 2 && plan.groups[1].count == 1 && plan.groups[2].count == 2);
    CHECK(plan.rows.size() == 5);
    int rows[5], slots = 4;
    int64_t pos[5];
    for (size_t t = 0; t < 5; ++t) { rows[t] = (int) plan.rows[t].slot; pos[t] = plan.rows[t].position; }
    CHECK(strata::core::batch_rows_error(rows, 5, pos, slots, std::min(8, strata::kernels::kWindowMaxT), 0, false,
                          strata::kernels::kVerifyNarrowT) == nullptr);
    // Owner 0 accepts its draft (its row-0 sample equals the draft it proposed), owner 1 finishes on its single row,
    // owner 2 rejects: its row-0 sample is 35, not the 31 it proposed, so 35 becomes its next pending input.
    const int32_t target[] = {11, 12, 21, 35, 32};
    std::vector<Result> result;
    CHECK(resolve(plan, target, 5, 1000, nullptr, 0, result, error));
    CHECK(result.size() == 3);
    CHECK(result[0].slot == 0 && result[0].accepted_rows == 2 && result[0].emitted_count == 2 &&
          result[0].committed_cells == 102 && !result[0].done && result[0].next == 12);
    CHECK(result[1].slot == 1 && result[1].accepted_rows == 1 && result[1].emitted_count == 1 &&
          result[1].committed_cells == 201 && result[1].done && result[1].next == 21);
    CHECK(result[2].slot == 2 && !result[2].accepted_draft && result[2].accepted_rows == 1 &&
          result[2].committed_cells == 301 && !result[2].done && result[2].next == 35);
    // An owner with no output left does not join the wave at all.
    const OwnerInput finished[1] = {{3, 34, 400, 40, 41, 0, 0xdd, true}};
    Plan none;
    CHECK(!make_plan(finished, 1, 1000, wave_row_capacity(4), nullptr, 0, none, error) && error == Error::invalid_owner);
}

// The eight-row wave with drafts accepted and rejected in the same step: the window holds the rows it ran, each
// owner's counters and positions stay its own, and the cells each owner commits are the rows it accepted.
static void full_wave_with_mixed_accepted_and_rejected_drafts() {
    const OwnerInput owners[4] = {
        {0, 41, 100, 10, 11, 4, 0x11, true},
        {1, 42, 200, 20, 21, 4, 0x22, true},
        {2, 43, 300, 30, 31, 4, 0x33, true},
        {3, 44, 400, 40, 41, 4, 0x44, true},
    };
    Plan plan;
    Error error{};
    CHECK(make_plan(owners, 4, 1000, wave_row_capacity(4), nullptr, 0, plan, error));
    CHECK(plan.rows.size() == 8 && plan.groups.size() == 4);
    const int32_t target[] = {11, 12, 99, 98, 31, 32, 97, 96};   // 0 and 2 match their draft, 1 and 3 do not
    std::vector<Result> result;
    CHECK(resolve(plan, target, 8, 1000, nullptr, 0, result, error));
    CHECK(result.size() == 4);
    CHECK(result[0].accepted_draft && result[0].accepted_rows == 2 && result[0].committed_cells == 102 &&
          result[0].emitted[0] == 10 && result[0].emitted[1] == 11 && result[0].next == 12);
    CHECK(!result[1].accepted_draft && result[1].accepted_rows == 1 && result[1].committed_cells == 201 &&
          result[1].emitted[0] == 20 && result[1].emitted[1] == -1 && result[1].next == 99);
    CHECK(result[2].accepted_draft && result[2].accepted_rows == 2 && result[2].committed_cells == 302 &&
          result[2].next == 32);
    CHECK(!result[3].accepted_draft && result[3].accepted_rows == 1 && result[3].committed_cells == 401 &&
          result[3].next == 97);
    for (size_t g = 0; g < plan.groups.size(); ++g) {
        CHECK(result[g].generation == owners[g].generation && result[g].slot == owners[g].slot);
        CHECK(plan.groups[g].coupled_counter == (uint64_t) plan.groups[g].position);   // the draft shares its owner's draw
    }
    // The next wave for the rejecting owners carries the replacement as its current token, still at its own position.
    const OwnerInput next_wave[2] = {{1, 42, 201, result[1].next, 100, 3, 0x22, true},
                                     {3, 44, 401, result[3].next, 101, 3, 0x44, true}};
    Plan again;
    CHECK(make_plan(next_wave, 2, 1000, wave_row_capacity(4), nullptr, 0, again, error));
    CHECK(again.rows.size() == 4 && again.rows[0].position == 201 && again.rows[2].position == 401 &&
          again.rows[0].token == 99 && again.rows[2].token == 97);
}

int main() {
    planner_preserves_owner_rows_positions_and_seed();
    owner_validation_and_row_budget_are_atomic();
    wave_rows_match_the_batch_window_the_engine_builds();
    one_to_four_owners_each_take_their_own_rows();
    maximum_speculative_wave_against_the_window_rule();
    uneven_owner_completion_in_one_wave();
    full_wave_with_mixed_accepted_and_rejected_drafts();
    sampled_match_accepts_and_mismatch_uses_target_sample();
    rejection_replacement_is_pending_until_the_next_wave_consumes_it();
    owner_order_permutation_keeps_slot_local_results();
    eos_and_output_limit_boundaries();
    malformed_plans_are_rejected_without_partial_results();
    malformed_samples_and_owner_penalties_fail_or_stay_isolated();
    if (failed) { std::fprintf(stderr, "sampled_mtp_batch_test: %d failed\n", failed); return 1; }
    std::puts("sampled_mtp_batch_test: ok (rows, Philox, accepted prefixes, owner isolation, and the wave row cap "
              "against the batch window the verifier holds)");
    return 0;
}
