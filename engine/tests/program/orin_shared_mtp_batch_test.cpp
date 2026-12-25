// Host protocol tests for the opt-in sampled-MTP batch lane (fake backend; no CUDA/model).
#include <algorithm>
#include <array>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <sstream>
#include <string>
#include <vector>

#include "strata/program/orin_shared_mtp_batch.hpp"

namespace {
using namespace strata::program::orin_shared_mtp_batch;
using Error = strata::program::orin_shared_serve::Error;

#define check(condition) do { if (!(condition)) { std::fprintf(stderr, "FAIL %s:%d: %s\n", __FILE__, __LINE__, #condition); std::abort(); } } while (0)

struct Fake {
    std::array<uint64_t, 4> generation{};
    std::array<bool, 4> live{};
    std::array<bool, 4> in_batch{};
    std::array<uint32_t, 4> max_new{};
    std::array<uint32_t, 4> prompt{};
    std::array<uint32_t, 4> reused{};
    std::array<uint32_t, 4> produced{};
    std::array<uint64_t, 4> seed{};
    std::array<int, 4> prefill_calls{};
    std::vector<std::string> events;
    uint32_t next_generation[4]{};
    int preflight_count = 0;
    int prefill_rounds = 0;
    int decode_round = 0;
    bool shutdown = false;
    bool finished_batch = false;

    bool create(uint32_t slot, uint64_t& out) {
        if (slot >= live.size() || live[slot]) return false;
        out = ++next_generation[slot];
        live[slot] = true;
        generation[slot] = out;
        events.push_back("create:" + std::to_string(slot));
        return true;
    }
    bool drop(uint32_t slot, uint64_t gen) {
        if (slot >= live.size() || !live[slot] || generation[slot] != gen || in_batch[slot]) return false;
        live[slot] = false;
        events.push_back("drop:" + std::to_string(slot));
        return true;
    }
    bool preflight_batch(const std::vector<Request>& requests, uint32_t, int64_t,
                         Error& error, std::array<uint32_t, 4>& reused_out) {
        ++preflight_count;
        error = Error::invalid_request;
        for (const auto& request : requests) {
            if (request.slot >= live.size() || !live[request.slot] || generation[request.slot] != request.generation) {
                error = Error::stale;
                return false;
            }
        }
        for (const auto& request : requests) {
            const auto slot = request.slot;
            in_batch[slot] = true;
            max_new[slot] = request.max_new;
            prompt[slot] = request.prompt_tokens;
            reused[slot] = slot == 0 ? 1 : 0;
            produced[slot] = 0;
            seed[slot] = request.sampling.seed;
            reused_out[slot] = reused[slot];
            // The parser's views are only valid until the pump reads the next control line.
            events.push_back("accept:" + std::to_string(slot) + ":seed=" + std::to_string(seed[slot]));
        }
        prefill_rounds = 0;
        decode_round = 0;
        error = Error::invalid_request;
        return true;
    }
    bool prefill_batch_unit(bool& ready) {
        events.push_back("prefill");
        ++prefill_rounds;
        ready = prefill_rounds >= 2;
        return true;
    }
    bool decode_batch_wave(std::vector<WaveOutput>& out) {
        if (prefill_rounds < 2) return false;
        events.push_back("decode");
        ++decode_round;
        out.clear();
        for (uint32_t slot = 0; slot < in_batch.size(); ++slot) {
            if (!in_batch[slot]) continue;
            WaveOutput item;
            item.slot = slot;
            item.generation = generation[slot];
            item.prompt_tokens = prompt[slot];
            item.reused = reused[slot];
            if (decode_round == 1 && slot == 0) item.tokens = {100, 101};
            else if (decode_round == 2 && slot == 0) item.tokens = {102};
            else item.tokens = {static_cast<int32_t>(200 + 10 * slot + decode_round)};
            item.produced = produced[slot] + (uint32_t) item.tokens.size();
            item.occupied = prompt[slot] + item.produced;
            item.done = item.produced == max_new[slot];
            produced[slot] = item.produced;
            out.push_back(item);
        }
        return true;
    }
    bool finish_run(uint32_t slot, uint64_t gen, uint32_t occupied) {
        if (!in_batch[slot] || generation[slot] != gen || occupied != prompt[slot] + max_new[slot]) return false;
        events.push_back("finish:" + std::to_string(slot));
        in_batch[slot] = false;
        return true;
    }
    bool cancel_generation(uint32_t slot, uint64_t gen) {
        if (slot >= live.size() || !in_batch[slot] || generation[slot] != gen) return false;
        in_batch[slot] = false;
        live[slot] = false;
        events.push_back("cancel:" + std::to_string(slot));
        return true;
    }
    bool finish_batch() {
        for (bool active : in_batch) if (active) return false;
        finished_batch = true;
        events.push_back("finish_batch");
        return true;
    }
    bool shutdown_fence() { shutdown = true; return true; }
};

void parser_is_strict_and_sampler_state_is_per_owner() {
    std::vector<Request> requests;
    const std::string line = "S_BATCH 2 0:7:3:111:0.8:40:0.9:0.1:2:8:1.2:0.1:0.2:10,11 "
                             "3:9:2:333:0:0:1:0:1:0:1:0:0:20";
    check(parse_batch(line, requests) && requests.size() == 2);
    check(requests[0].slot == 0 && requests[0].generation == 7 && requests[0].prompt_tokens == 2);
    check(requests[0].sampling.seed == 111 && requests[0].sampling.temperature == 0.8f && !requests[0].sampling.greedy);
    check(requests[0].sampling.penalty_last_n == 8 && requests[0].prompt_csv == "10,11");
    check(requests[1].slot == 3 && requests[1].generation == 9 && requests[1].sampling.seed == 333);
    check(requests[1].sampling.greedy && requests[1].sampling.top_k == 0 && requests[1].prompt_tokens == 1);
    check(!parse_batch("S_BATCH 2 0:7:3:1:0.8:40:0.9:0.1:2:8:1.2:0.1:0.2:10 0:8:2:2:0.8:40:0.9:0.1:2:8:1.2:0.1:0.2:20", requests));
    check(!parse_batch("S_BATCH 1 0:7:3:1:-1:40:0.9:0.1:2:8:1.2:0.1:0.2:10", requests));
    check(!parse_batch("S_BATCH 1 0:7:3:1:0.8:65:0.9:0.1:2:8:1.2:0.1:0.2:10", requests));
    check(!parse_batch("S_BATCH 1 0:7:3:1:0.8:40:0.9:0.1:2:8:1.2:0.1:0.2:10,", requests));
    check(!parse_batch("S_BATCH 1 0:7:3:1:0.8:40:0.9:0.1:2:8:1.2:0.1:0.2:10 extra", requests));
    check(!parse_batch("S_BATCH 0", requests));
}

void sampled_results_preserve_the_wire_occupancy_contract() {
    using strata::core::sampled_mtp::Error;
    using strata::core::sampled_mtp::OwnerInput;
    using strata::core::sampled_mtp::Plan;
    using strata::core::sampled_mtp::Result;
    using strata::core::sampled_mtp::make_plan;
    using strata::core::sampled_mtp::resolve;

    const OwnerInput first_owner[] = {{1, 12, 100, 10, 11, 3, 0x1234, true}};
    Plan first_plan;
    Error error{};
    check(make_plan(first_owner, 1, 100, 8, nullptr, 0, first_plan, error));
    const int32_t rejected_target[] = {12, 13};
    std::vector<Result> first_result;
    check(resolve(first_plan, rejected_target, 2, 100, nullptr, 0, first_result, error));
    check(first_result.size() == 1 && first_result[0].next == 12 && first_result[0].emitted_count == 1);
    WaveOutput first;
    check(to_wave_output(first_result[0], 100, 0, 0, 100, first));
    check(first.tokens == std::vector<int32_t>{10} && first.produced == 1 && first.occupied == 101);

    const OwnerInput second_owner[] = {{1, 12, 101, first_result[0].next, 13, 2, 0x1234, true}};
    Plan second_plan;
    check(make_plan(second_owner, 1, 100, 8, nullptr, 0, second_plan, error));
    const int32_t accepted_target[] = {13, 14};
    std::vector<Result> second_result;
    check(resolve(second_plan, accepted_target, 2, 100, nullptr, 0, second_result, error));
    WaveOutput second;
    check(to_wave_output(second_result[0], 100, 0, first.produced, 100, second));
    check(second.tokens == std::vector<int32_t>({12, 13}) && second.produced == 3 && second.occupied == 103);

    Result malformed = second_result[0];
    ++malformed.committed_cells;
    WaveOutput rejected;
    check(!to_wave_output(malformed, 100, 0, first.produced, 100, rejected));
}

void prompt_tail_rows_are_serial_but_decode_keeps_real_multi_owner_waves() {
    using namespace strata::core::sampled_mtp;
    const PromptTailRow tails[] = {{0, 279, 33}, {1, 608, 35}};
    std::vector<PromptTailRow> observed;
    check(run_prompt_tail_rows_serial(tails, 2, [&](const PromptTailRow& row) {
        observed.push_back(row); // one callback is one single-owner verifier call
        return true;
    }));
    check(observed.size() == 2 && observed[0].slot == 0 && observed[0].token == 279 && observed[0].position == 33);
    check(observed[1].slot == 1 && observed[1].token == 608 && observed[1].position == 35);
    check(run_prompt_tail_rows_serial(nullptr, 0, [](const PromptTailRow&) { return false; }));
    check(!run_prompt_tail_rows_serial(nullptr, 1, [](const PromptTailRow&) { return true; }));

    size_t calls = 0;
    check(!run_prompt_tail_rows_serial(tails, 2, [&](const PromptTailRow&) { return ++calls < 2; }));
    check(calls == 2); // a refusal stops before another owner's tail is submitted

    const OwnerInput owners[] = {{0, 1, 38, 279, 2763, 8, 0x534D5450, true},
                                 {1, 2, 40, 608, 391, 8, 0x534D5451, true}};
    Plan plan;
    strata::core::sampled_mtp::Error error{};
    check(make_plan(owners, 2, 65536, wave_row_capacity(2), nullptr, 0, plan, error));
    check(plan.rows.size() == 4 && plan.groups.size() == 2);
    check(plan.rows[0].slot == 0 && plan.rows[1].slot == 0 &&
          plan.rows[2].slot == 1 && plan.rows[3].slot == 1);
}

void terminal_and_last_output_boundaries_reach_wire_output() {
    using strata::core::sampled_mtp::Error;
    using strata::core::sampled_mtp::OwnerInput;
    using strata::core::sampled_mtp::Plan;
    using strata::core::sampled_mtp::Result;
    using strata::core::sampled_mtp::make_plan;
    using strata::core::sampled_mtp::resolve;

    const int32_t eos[] = {2};
    const OwnerInput owners[] = {
        {0, 1, 10, 2, 9, 4, 0x10, true}, // current EOS suppresses the draft row
        {1, 2, 20, 6, 7, 1, 0x20, true}, // remaining budget permits only the final current token
    };
    Plan plan;
    Error error{};
    check(make_plan(owners, 2, 100, 8, eos, 1, plan, error));
    check(plan.groups.size() == 2 && plan.groups[0].count == 1 && plan.groups[1].count == 1);

    const int32_t target[] = {3, 8};
    std::vector<Result> results;
    check(resolve(plan, target, 2, 100, eos, 1, results, error));
    check(results.size() == 2);
    check(results[0].terminal && results[0].done && results[0].emitted_count == 1 &&
          results[0].emitted[0] == 2 && results[0].emitted[1] == -1 && results[0].committed_cells == 11);
    check(!results[1].terminal && results[1].done && results[1].emitted_count == 1 &&
          results[1].emitted[0] == 6 && results[1].emitted[1] == -1 && results[1].committed_cells == 21);

    WaveOutput terminal, final_token;
    check(to_wave_output(results[0], 10, 0, 0, 100, terminal));
    check(terminal.tokens == std::vector<int32_t>{2} && terminal.done && terminal.produced == 1 && terminal.occupied == 11);
    check(to_wave_output(results[1], 20, 0, 0, 100, final_token));
    check(final_token.tokens == std::vector<int32_t>{6} && final_token.done &&
          final_token.produced == 1 && final_token.occupied == 21);
}

void batch_protocol_prefills_then_emits_only_verified_owner_tokens() {
    Fake fake;
    std::istringstream input(
        "S_NEW 0\nS_NEW 1\n"
        "S_BATCH 2 0:1:3:111:0.8:40:0.9:0:1:0:1:0:0:10,11 "
        "1:1:2:222:0.7:30:1:0:1:4:1.1:0.1:0.2:20\n"
        "S_NEXT_BATCH\nS_NEXT_BATCH\nS_NEXT_BATCH\nS_NEXT_BATCH\nS_QUIT\n");
    std::ostringstream output;
    check(pump(input, output, fake, 64, 1000, 4096) == Status::quit);
    const std::string expected =
          "S_READY 2 4 1048576 262144\n"
          "S_NEW 0 1\nS_NEW 1 1\n"
          "S_ACCEPT_BATCH 2 0:1:2:1 1:1:1:0\n"
          "S_POLL_BATCH\nS_POLL_BATCH\nS_PREFILLED_BATCH\nS_POLL_BATCH\n"
          "S_T 0 1 100\nS_T 0 1 101\nS_T 1 1 211\nS_POLL_BATCH\n"
          "S_T 0 1 102\nS_DONE 0 1 2 1 3 5\n"
          "S_T 1 1 212\nS_DONE 1 1 1 0 2 3\nS_BYE\n";
    if (output.str() != expected) std::fprintf(stderr, "actual batch output:\n%s", output.str().c_str());
    check(output.str() == expected);
    check(fake.finished_batch && fake.shutdown && fake.seed[0] == 111 && fake.seed[1] == 222);
    check(fake.events[2] == "accept:0:seed=111" && fake.events[3] == "accept:1:seed=222");
}

void cancellation_is_generation_scoped_and_does_not_stop_survivor() {
    Fake fake;
    std::istringstream input(
        "S_NEW 0\nS_NEW 1\n"
        "S_BATCH 2 0:1:3:111:0.8:40:0.9:0:1:0:1:0:0:10 "
        "1:1:2:222:0.7:30:1:0:1:4:1.1:0.1:0.2:20\n"
        "S_NEXT_BATCH\nS_CANCEL 0 1\nS_NEXT_BATCH\nS_NEXT_BATCH\nS_NEXT_BATCH\nS_QUIT\n");
    std::ostringstream output;
    check(pump(input, output, fake, 64, 1000, 4096) == Status::quit);
    check(output.str().find("S_CANCELLED 0 1\n") != std::string::npos);
    check(output.str().find("S_T 0 1 ") == std::string::npos);
    check(output.str().find("S_T 1 1 211\n") != std::string::npos);
    check(output.str().find("S_DONE 1 1 1 0 2 3\n") != std::string::npos);
    check(fake.events.end() != std::find(fake.events.begin(), fake.events.end(), "cancel:0"));
    check(fake.finished_batch && fake.shutdown && !fake.live[0] && fake.live[1]);
}

void capacity_and_stale_batch_preflight_do_not_partially_admit() {
    Fake fake;
    std::istringstream input(
        "S_NEW 0\nS_NEW 1\n"
        "S_BATCH 2 0:1:5:10:0.8:20:1:0:1:0:1:0:0:10 1:1:2:20:0.8:20:1:0:1:0:1:0:0:20\n"
        "S_BATCH 2 0:1:2:10:0.8:20:1:0:1:0:1:0:0:10 1:2:2:20:0.8:20:1:0:1:0:1:0:0:20\n"
        "S_QUIT\n");
    std::ostringstream output;
    check(pump(input, output, fake, 5, 1000, 4096) == Status::quit);
    check(output.str().find("S_ERR capacity\n") != std::string::npos);
    check(output.str().find("S_ERR stale\n") != std::string::npos);
    check(fake.preflight_count == 1 && !fake.in_batch[0] && !fake.in_batch[1]);
}

void eof_fences_active_batch_and_partial_control_is_fatal() {
    Fake idle_eof;
    std::istringstream idle_input;
    std::ostringstream idle_output;
    check(pump(idle_input, idle_output, idle_eof, 64, 1000, 4096) == Status::idle_eof);
    check(idle_eof.shutdown);

    const std::string prefix =
        "S_NEW 0\nS_BATCH 1 0:1:3:10:0.8:20:1:0:1:0:1:0:0:10\nS_NEXT_BATCH\n";
    Fake clean_eof;
    std::istringstream eof_input(prefix);
    std::ostringstream eof_output;
    check(pump(eof_input, eof_output, clean_eof, 64, 1000, 4096) == Status::idle_eof);
    check(clean_eof.shutdown);

    Fake partial;
    std::istringstream partial_input(prefix + "S_CANCEL 0 1");
    std::ostringstream partial_output;
    check(pump(partial_input, partial_output, partial, 64, 1000, 4096) == Status::fatal);
    check(partial.shutdown);
}

void stale_cancel_and_unverified_wave_fail_closed() {
    Fake fake;
    std::istringstream input("S_NEW 0\nS_BATCH 1 0:1:2:10:0.8:20:1:0:1:0:1:0:0:10\nS_CANCEL 0 2\n");
    std::ostringstream output;
    check(pump(input, output, fake, 64, 1000, 4096) == Status::fatal);
    check(output.str().find("S_CANCELLED") == std::string::npos);

    struct BadWave : Fake {
        bool decode_batch_wave(std::vector<WaveOutput>& out) {
            out.clear();
            WaveOutput item;
            item.slot = 0; item.generation = 1; item.prompt_tokens = 1; item.reused = 0;
            item.tokens = {1001}; item.produced = 1; item.occupied = 2; item.done = false;
            out.push_back(item);
            return true;
        }
    } bad;
    std::istringstream input2("S_NEW 0\nS_BATCH 1 0:1:2:10:0.8:20:1:0:1:0:1:0:0:10\nS_NEXT_BATCH\nS_NEXT_BATCH\nS_NEXT_BATCH\n");
    std::ostringstream output2;
    check(pump(input2, output2, bad, 64, 1000, 4096) == Status::fatal);
    check(output2.str().find("S_T ") == std::string::npos);
}
}

int main() {
    parser_is_strict_and_sampler_state_is_per_owner();
    sampled_results_preserve_the_wire_occupancy_contract();
    prompt_tail_rows_are_serial_but_decode_keeps_real_multi_owner_waves();
    terminal_and_last_output_boundaries_reach_wire_output();
    batch_protocol_prefills_then_emits_only_verified_owner_tokens();
    cancellation_is_generation_scoped_and_does_not_stop_survivor();
    capacity_and_stale_batch_preflight_do_not_partially_admit();
    eof_fences_active_batch_and_partial_control_is_fatal();
    stale_cancel_and_unverified_wave_fail_closed();
}
