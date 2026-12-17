// Parallel sampled-MTP row, Philox, accepted-prefix, and owner-isolation contract (header-only; no GPU).
#include <array>
#include <cstdio>
#include <vector>

#include "strata/core/sampled_mtp_batch.hpp"
#include "strata/kernels/sampler.hpp"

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

int main() {
    planner_preserves_owner_rows_positions_and_seed();
    owner_validation_and_row_budget_are_atomic();
    sampled_match_accepts_and_mismatch_uses_target_sample();
    rejection_replacement_is_pending_until_the_next_wave_consumes_it();
    owner_order_permutation_keeps_slot_local_results();
    eos_and_output_limit_boundaries();
    malformed_plans_are_rejected_without_partial_results();
    malformed_samples_and_owner_penalties_fail_or_stay_isolated();
    if (failed) { std::fprintf(stderr, "sampled_mtp_batch_test: %d failed\n", failed); return 1; }
    std::puts("sampled_mtp_batch_test: ok");
    return 0;
}
