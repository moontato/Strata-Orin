#include "strata/program/orin_shared_serve.hpp"
#include "strata/core/logit_bias.hpp"
#include "strata/program/orin_shared_serve_checkpoints.hpp"

#include <cassert>
#include <sstream>
#include <string>
#include <vector>

namespace {
using namespace strata::program::orin_shared_serve;

struct Fake {
    uint64_t current[4]{};
    uint64_t next_generation[4]{};
    std::vector<std::string> events;
    std::vector<int64_t> committed;
    uint32_t prompt_tokens = 0;
    uint32_t reused = 0;
    uint32_t prefilled = 0;
    uint32_t decoded = 0;
    bool cancel_cleared = false;
    bool incomplete_prefill = false;
    bool shutdown = false;

    bool create(uint32_t slot, uint64_t& generation) {
        generation = ++next_generation[slot];
        current[slot] = generation;
        events.push_back("create:" + std::to_string(slot));
        return true;
    }
    bool drop(uint32_t slot, uint64_t generation) {
        if (current[slot] != generation) return false;
        current[slot] = 0;
        events.push_back("drop:" + std::to_string(slot));
        return true;
    }
    bool preflight(uint32_t slot, uint64_t generation, uint32_t, std::string_view prompt,
                   uint32_t, int64_t, Error& error, uint32_t& reused_out) {
        if (current[slot] != generation) { error = Error::stale; return false; }
        if (prompt == "bad") { error = Error::invalid_request; return false; }
        prompt_tokens = 1;
        for (char c : prompt) if (c == ',') ++prompt_tokens;
        prefilled = 0;
        decoded = 0;
        reused_out = reused;
        events.push_back("preflight:" + std::to_string(slot));
        return true;
    }
    bool prefill_unit(uint32_t slot, uint64_t, std::string_view, bool& completed) {
        ++prefilled;
        events.push_back("prefill:" + std::to_string(slot));
        completed = !incomplete_prefill && prefilled == prompt_tokens - reused;
        return true;
    }
    bool decode(uint32_t slot, uint64_t, int64_t& token) {
        token = 30 + decoded++;
        committed.push_back(token);
        events.push_back("decode:" + std::to_string(slot));
        return true;
    }
    bool finish_run(uint32_t slot, uint64_t generation, uint32_t occupied) {
        return current[slot] == generation && occupied == prompt_tokens + decoded;
    }
    bool cancel_generation(uint32_t slot, uint64_t generation) {
        if (current[slot] != generation) return false;
        current[slot] = 0;
        committed.clear();
        cancel_cleared = true;
        events.push_back("cancel-clear:" + std::to_string(slot));
        return true;
    }
    bool shutdown_fence() { shutdown = true; return true; }
};

void check(bool condition) { assert(condition); }

void partial_prefill_natural_ack_and_quit() {
    Fake fake;
    fake.reused = 1;
    std::istringstream input("S_NEW 1\nS_RUN 1 1 2 10,11\nS_NEXT 1 1\nS_NEXT 1 1\nS_NEXT 1 1\nS_NEXT 1 1\nS_QUIT\n");
    std::ostringstream output;
    check(pump(input, output, fake, 8, 100, 256) == Status::quit);
    check(output.str() == "S_READY 1 4 1048576 262144\nS_NEW 1 1\nS_ACCEPT 1 1\nS_POLL 1 1\nS_POLL 1 1\nS_T 1 1 30\nS_T 1 1 31\nS_DONE 1 1 2 1 2 4\nS_BYE\n");
    check(fake.prefilled == 1 && fake.decoded == 2 && fake.shutdown);
    check(fake.current[1] == 1 && fake.current[0] == 0);
}

void capacity_rejects_prompt_plus_requested_before_backend_work() {
    Fake fake;
    std::istringstream input("S_NEW 0\nS_RUN 0 1 2 1,2,3\nS_QUIT\n");
    std::ostringstream output;
    check(pump(input, output, fake, 4, 100, 256) == Status::quit);
    check(output.str() == "S_READY 1 4 1048576 262144\nS_NEW 0 1\nS_ERR capacity\nS_BYE\n");
    check(fake.events.size() == 1 && fake.events[0] == "create:0");
}

void exact_reuse_and_early_finish_reports_occupancy() {
    Fake fake;
    fake.reused = 2;
    std::istringstream input("S_NEW 3\nS_RUN 3 1 3 10,11\nS_NEXT 3 1\nS_FINISH 3 1\nS_QUIT\n");
    std::ostringstream output;
    check(pump(input, output, fake, 8, 100, 256) == Status::quit);
    check(output.str() == "S_READY 1 4 1048576 262144\nS_NEW 3 1\nS_ACCEPT 3 1\nS_POLL 3 1\nS_T 3 1 30\nS_DONE 3 1 2 2 1 3\nS_BYE\n");
    check(fake.prefilled == 0 && fake.decoded == 1 && fake.current[3] == 1);
}

void decode_cancel_clears_only_target_generation() {
    Fake fake;
    fake.current[2] = 9;
    std::istringstream input("S_NEW 0\nS_RUN 0 1 2 10\nS_NEXT 0 1\nS_NEXT 0 1\nS_CANCEL 0 1\nS_QUIT\n");
    std::ostringstream output;
    check(pump(input, output, fake, 8, 100, 256) == Status::quit);
    check(fake.cancel_cleared && fake.current[0] == 0 && fake.current[2] == 9 && fake.committed.empty());
    check(output.str().find("S_T 0 1 30\n") != std::string::npos);
    check(output.str().find("S_CANCELLED 0 1\n") != std::string::npos);
    check(output.str().find("S_DONE") == std::string::npos);
}

void final_token_cancel_continues_to_next_lifecycle_frame() {
    Fake fake;
    std::istringstream input("S_NEW 0\nS_RUN 0 1 1 10\nS_NEXT 0 1\nS_NEXT 0 1\nS_CANCEL 0 1\nS_NEW 0\nS_QUIT\n");
    std::ostringstream output;
    check(pump(input, output, fake, 8, 100, 256) == Status::quit);
    check(output.str() == "S_READY 1 4 1048576 262144\nS_NEW 0 1\nS_ACCEPT 0 1\nS_POLL 0 1\nS_POLL 0 1\nS_T 0 1 30\nS_CANCELLED 0 1\nS_NEW 0 2\nS_BYE\n");
    check(fake.cancel_cleared && fake.current[0] == 2 && output.str().find("S_DONE") == std::string::npos);
}

void incomplete_prefill_is_fatal_without_decode() {
    Fake fake;
    fake.incomplete_prefill = true;
    std::istringstream input("S_NEW 0\nS_RUN 0 1 1 10\nS_NEXT 0 1\nS_QUIT\n");
    std::ostringstream output;
    check(pump(input, output, fake, 8, 100, 256) == Status::fatal);
    check(fake.prefilled == 1 && fake.decoded == 0);
}

void malformed_control_is_fatal_without_extra_device_work() {
    Fake fake;
    std::istringstream input("S_NEW 0\nS_RUN 0 1 1 2\nS_NEXT 0 1\nwrong\n");
    std::ostringstream output;
    check(pump(input, output, fake, 8, 100, 256) == Status::fatal);
    check(fake.prefilled == 1 && fake.decoded == 0);
    check(fake.events == std::vector<std::string>({"create:0", "preflight:0", "prefill:0"}));
}

void reused_prefix_cannot_exceed_prompt() {
    Fake fake;
    fake.reused = 3;
    std::istringstream input("S_NEW 0\nS_RUN 0 1 1 10,11\nS_QUIT\n");
    std::ostringstream output;
    check(pump(input, output, fake, 8, 100, 256) == Status::quit);
    check(output.str() == "S_READY 1 4 1048576 262144\nS_NEW 0 1\nS_ERR prefix\nS_BYE\n");
    check(fake.prefilled == 0 && fake.decoded == 0);
}

void initial_decode_cancel_and_reused_bounds() {
    Fake fake;
    fake.reused = 2;
    fake.current[1] = 7;
    std::istringstream input("S_NEW 0\nS_RUN 0 1 1 10,11\nS_CANCEL 0 1\n");
    std::ostringstream output;
    check(pump(input, output, fake, 8, 100, 256) == Status::idle_eof);
    check(fake.prefilled == 0 && fake.decoded == 0 && fake.current[1] == 7 && fake.cancel_cleared);
}

void parser_is_strict_and_counts_prompt() {
    Request request;
    check(parse_request("S_QUIT", request) && request.kind == Request::Kind::quit);
    check(!parse_request("S_QUIT ", request));
    check(!parse_request("S_NEW 0 extra", request));
    check(!parse_request("S_RUN 0 1 2 ", request));
    check(!parse_request("S_RUN 0 1 2 1 2", request));
    check(parse_request("S_RUN 0 1 2 10,11,12", request) && request.prompt_tokens == 3);
    // Pictures: a named grid per picture, or count zero for "this run names no picture".
    check(parse_request("S_IMG 0 1 1 0123456789abcdef:4:6", request) && request.kind == Request::Kind::images &&
          request.image_count == 1 && request.image_clause == "0123456789abcdef:4:6");
    check(parse_request("S_IMG 0 1 0", request) && request.kind == Request::Kind::images && !request.image_count);
    check(!parse_request("S_IMG 0 1 0 0123456789abcdef:4:6", request));
    check(!parse_request("S_IMG 0 1", request));
    check(!parse_request("S_IMG 0 1 1 0123456789abcdef:4", request));
    check(!parse_request("S_IMG 0 1 2 0123456789abcdef:4:6", request));
}

// A backend that has no picture path refuses the frame instead of stopping the lane.
void picture_frame_on_a_text_only_backend_is_a_named_refusal() {
    Fake fake;
    std::istringstream input("S_NEW 0\nS_IMG 0 1 0\nS_IMG 0 1 1 0123456789abcdef:4:6\nS_QUIT\n");
    std::ostringstream output;
    check(pump(input, output, fake, 8, 100, 256) == Status::quit);
    check(output.str() == "S_READY 1 4 1048576 262144\nS_NEW 0 1\nS_ERR invalid_request\nS_ERR invalid_request\nS_BYE\n");
    check(fake.prefilled == 0 && fake.decoded == 0);
}

// S_CFG is the sampling clause of the sampled-MTP batch lane, in the same order and with the same ranges (minus
// max_new, which S_RUN carries).  A value either lane would refuse is refused before any backend sees it.
void sampling_frame_parses_the_clause_and_refuses_what_is_out_of_range() {
    Request request;
    check(parse_request("S_CFG 0 1 7 0.7 40 0.9 0.05 2 64 1.1 -0.2 0.3", request) &&
          request.kind == Request::Kind::sampling && request.sampling.seed == 7 &&
          request.sampling.temperature == 0.7f && request.sampling.top_k == 40 &&
          request.sampling.top_p == 0.9f && request.sampling.min_p == 0.05f && request.sampling.min_keep == 2 &&
          request.sampling.penalty_last_n == 64 && request.sampling.penalty_repeat == 1.1f &&
          request.sampling.penalty_freq == -0.2f && request.sampling.penalty_present == 0.3f &&
          !request.sampling.greedy && request.sampling.logit_bias == nullptr);
    // The shape a greedy request would carry: temperature 0 says the pick is the argmax.
    check(parse_request("S_CFG 3 9 0 0 0 1 0 1 0 1 0 0", request) && request.kind == Request::Kind::sampling &&
          request.sampling.greedy && request.sampling.temperature == 0.0f && request.generation == 9);
    // Exponent spelling is the same number (the batch clause reads it the same way); nan and inf are not numbers here.
    check(parse_request("S_CFG 0 1 0 7e-1 0 1 0 1 0 1 0 0", request) && request.sampling.temperature == 0.7f);
    check(!parse_request("S_CFG 0 1 0 nan 0 1 0 1 0 1 0 0", request));
    check(!parse_request("S_CFG 0 1 0 inf 0 1 0 1 0 1 0 0", request));
    check(!parse_request("S_CFG 0 1 0 0x1p-1 0 1 0 1 0 1 0 0", request));
    check(!parse_request("S_CFG 0 1 0 0.7x 0 1 0 1 0 1 0 0", request));
    check(!parse_request("S_CFG 0 1 0 0.7 65 1 0 1 0 1 0 0", request));        // top_k past 64
    check(!parse_request("S_CFG 0 1 0 0.7 0 1 0 0 0 1 0 0", request));         // min_keep zero
    check(!parse_request("S_CFG 0 1 0 0.7 0 1 0 1 4097 1 0 0", request));      // penalty window past 4096
    check(!parse_request("S_CFG 0 1 0 -0.5 0 1 0 1 0 1 0 0", request));        // temperature below zero
    check(!parse_request("S_CFG 0 1 0 0.7 0 1.1 0 1 0 1 0 0", request));       // top_p past one
    check(!parse_request("S_CFG 0 1 0 0.7 0 1 0 1 0 0.009 0 0", request));     // penalty_repeat below its floor
    check(!parse_request("S_CFG 0 1 0 0.7 0 1 0 1 0 1 101 0", request));       // penalty_freq past its bound
    check(!parse_request("S_CFG 0 1 -1 0.7 0 1 0 1 0 1 0 0", request));        // a seed is not negative
    check(!parse_request("S_CFG 4 1 0 0 0 1 0 1 0 1 0 0", request));           // a slot the lane does not have
    check(!parse_request("S_CFG 0 0 0 0 0 1 0 1 0 1 0 0", request));           // generation zero is no lease
    check(!parse_request("S_CFG 0 1 0 0.7 0 1 0 1 0 1 0", request));           // a field missing
    check(!parse_request("S_CFG 0 1 0 0.7 0 1 0 1 0 1 0 0 0", request));       // a field too many
    check(!parse_request("S_CFG 0 1 0 0.7 0 1 0 1 0 1 0 0 ", request));        // a trailing space
    check(!parse_request("S_CFG 0 1  0 0.7 0 1 0 1 0 1 0 0", request));        // a double space
    check(!parse_request("S_CFG 0 1", request));
    check(!parse_request("S_CFGX 0 1 0 0 0 1 0 1 0 1 0 0", request));
    check(!parse_request("S_CFG 0 1 0 0 0 1 0 1 0 1 0 0 extra", request));
}

// A backend built without a sampling path refuses the frame by name; the greedy protocol it does answer is intact.
void sampling_frame_on_a_backend_without_sampling_is_a_named_refusal() {
    Fake fake;
    std::istringstream input("S_NEW 0\nS_CFG 0 1 7 0.7 40 0.9 0.05 2 64 1.1 -0.2 0.3\nS_RUN 0 1 1 10\nS_NEXT 0 1\nS_NEXT 0 1\nS_FINISH 0 1\nS_QUIT\n");
    std::ostringstream output;
    check(pump(input, output, fake, 8, 100, 256) == Status::quit);
    check(output.str() ==
          "S_READY 1 4 1048576 262144\nS_NEW 0 1\nS_ERR invalid_request\nS_ACCEPT 0 1\nS_POLL 0 1\nS_POLL 0 1\nS_T 0 1 30\n"
          "S_DONE 0 1 1 0 1 2\nS_BYE\n");
    check(fake.prefilled == 1 && fake.decoded == 1);   // the refusal did not disturb the greedy run that followed
}

// A backend that has apply_sampling is called with the parameters exactly as the parser read them, and its reply
// names the lease that was configured.
struct FakeSampling : Fake {
    std::vector<strata::kernels::SamplerParams> seen;
    bool apply_sampling(uint32_t slot, uint64_t generation, const strata::kernels::SamplerParams& params,
                        Error& error, std::string& reply) {
        if (current[slot] != generation) { error = Error::stale; return false; }
        seen.push_back(params);
        events.push_back("sampling:" + std::to_string(slot));
        reply = "S_CFG " + std::to_string(slot) + " " + std::to_string(generation);
        return true;
    }
};

void sampling_frame_reaches_a_backend_that_has_it() {
    FakeSampling fake;
    std::istringstream input("S_NEW 0\nS_CFG 0 1 7 0.7 40 0.9 0.05 2 64 1.1 -0.2 0.3\nS_RUN 0 1 1 10\n"
                             "S_NEXT 0 1\nS_NEXT 0 1\nS_FINISH 0 1\nS_CFG 0 1 0 0 0 1 0 1 0 1 0 0\n"
                             "S_CFG 0 9 0 0 0 1 0 1 0 1 0 0\nS_QUIT\n");
    std::ostringstream output;
    check(pump(input, output, fake, 8, 100, 256) == Status::quit);
    check(output.str() ==
          "S_READY 1 4 1048576 262144\nS_NEW 0 1\nS_CFG 0 1\nS_ACCEPT 0 1\nS_POLL 0 1\nS_POLL 0 1\nS_T 0 1 30\n"
          "S_DONE 0 1 1 0 1 2\nS_CFG 0 1\nS_ERR stale\nS_BYE\n");
    check(fake.seen.size() == 2);
    check(fake.seen[0].seed == 7 && fake.seen[0].temperature == 0.7f && fake.seen[0].top_k == 40 &&
          fake.seen[0].top_p == 0.9f && fake.seen[0].min_p == 0.05f && fake.seen[0].min_keep == 2 &&
          fake.seen[0].penalty_last_n == 64 && fake.seen[0].penalty_repeat == 1.1f &&
          fake.seen[0].penalty_freq == -0.2f && fake.seen[0].penalty_present == 0.3f && !fake.seen[0].greedy);
    check(fake.seen[1].greedy);   // the second frame carries temperature 0
    check(fake.events == std::vector<std::string>({"create:0", "sampling:0", "preflight:0", "prefill:0", "decode:0", "sampling:0"}));
}

struct FakeBias : FakeSampling {
    std::vector<float> bias[4];
    std::vector<bool> run_bias;
    bool apply_logit_bias(uint32_t slot, uint64_t generation, std::string_view clause, int64_t vocab,
                          Error& error, std::string& reply) {
        if (current[slot] != generation) { error = Error::stale; return false; }
        std::vector<float> parsed;
        std::string why;
        if (!strata::core::parse_logit_bias(std::string(clause), (int)vocab, parsed, why)) {
            error = Error::invalid_request; return false;
        }
        bias[slot] = std::move(parsed);
        reply = "S_BIAS " + std::to_string(slot) + " " + std::to_string(generation);
        return true;
    }
    bool preflight(uint32_t slot, uint64_t gen, uint32_t max_new, std::string_view prompt,
                   uint32_t capacity, int64_t vocab, Error& error, uint32_t& reuse) {
        if (!Fake::preflight(slot, gen, max_new, prompt, capacity, vocab, error, reuse)) return false;
        run_bias.push_back(!bias[slot].empty());
        return true;
    }
    bool decode(uint32_t slot, uint64_t gen, int64_t& token) {
        if (!Fake::decode(slot, gen, token)) return false;
        token = 0; return true;
    }
    bool finish_run(uint32_t slot, uint64_t gen, uint32_t occupied) {
        if (!Fake::finish_run(slot, gen, occupied)) return false;
        bias[slot].clear(); return true;
    }
    bool drop(uint32_t slot, uint64_t gen) {
        if (!Fake::drop(slot, gen)) return false;
        bias[slot].clear(); return true;
    }
};

void bias_reuse_guard() {
    const std::vector<int64_t> prompt{1, 2, 3, 4};
    ServingCheckpointSelection selected;
    ServingCheckpointManager manager(1, ServingCheckpointConfig{true, 1, 3, 1, -1});
    ServingCheckpointRecord short_record;
    short_record.cells = 3; short_record.ids = {1, 2, 3}; short_record.pages = {0}; short_record.next = 5;
    manager.insert(0, short_record);
    ServingCheckpointRecord full;
    full.cells = 4; full.ids = {1, 2, 3, 4}; full.pages = {0}; full.next = 6; full.next_biased = true;
    manager.insert(0, full);
    auto choose = [&](const ServingCheckpointManager* chain, uint32_t current, bool exact, bool bias, bool prior) {
        return select_serving_reuse(chain, 0, prompt, current, current, exact, bias, prior, selected);
    };
    check(choose(nullptr, 4, true, false, false) == ServingReuse::exact);
    check(choose(nullptr, 4, true, true, false) == ServingReuse::refused);
    check(choose(nullptr, 4, true, false, true) == ServingReuse::refused);
    check(choose(&manager, 4, true, true, false) == ServingReuse::checkpoint && selected.cells == 3);
    check(choose(&manager, 4, true, false, true) == ServingReuse::checkpoint && selected.cells == 3);
    check(choose(nullptr, 3, true, true, true) == ServingReuse::exact);
    check(select_serving_reuse(nullptr, 0, prompt, 4, 4, true, false, false, selected, true) == ServingReuse::refused);
    check(select_serving_reuse(&manager, 0, prompt, 4, 4, true, false, false, selected, true) ==
          ServingReuse::checkpoint && selected.cells == 3);
    check(select_serving_reuse(nullptr, 0, prompt, 3, 3, true, false, false, selected, true) == ServingReuse::exact);
    check(select_serving_reuse(&manager, 0, prompt, 6, 6, false, false, false, selected, true) ==
          ServingReuse::checkpoint && selected.cells == 3);
    check(choose(&manager, 6, false, false, false) == ServingReuse::checkpoint && selected.cells == 3);
    check(choose(&manager, 6, false, true, false) == ServingReuse::checkpoint && selected.cells == 3);
    full.next_biased = false;
    manager.insert(0, full);
    check(choose(&manager, 6, false, false, false) == ServingReuse::checkpoint && selected.cells == 4);
    ServingCheckpointManager only_full(1, ServingCheckpointConfig{true, 1, 3, 1, -1});
    full.next_biased = true;
    only_full.insert(0, full);
    check(choose(&only_full, 6, false, false, false) == ServingReuse::refused);
}

struct FakeLogprobs : FakeBias {
    int k[4] = {-1, -1, -1, -1};
    bool apply_logprobs(uint32_t slot, uint64_t gen, int top_k, Error& error, std::string& reply) {
        if (current[slot] != gen) { error = Error::stale; return false; }
        k[slot] = top_k;
        reply = "S_LP " + std::to_string(slot) + " " + std::to_string(gen);
        return true;
    }
    bool token_logprob(uint32_t slot, uint64_t gen, std::string& clause) const {
        if (current[slot] != gen || k[slot] < 0) return false;
        clause = k[slot] == 0 ? "-0.100000" :
                 decoded == 1 ? "-0.100000 0:-0.100000" : "-0.200000 0:-0.200000";
        return true;
    }
    bool finish_run(uint32_t slot, uint64_t gen, uint32_t occupied) {
        if (!FakeBias::finish_run(slot, gen, occupied)) return false;
        k[slot] = -1;
        return true;
    }
};

void logprobs_protocol() {
    std::string next = "candidate-1", emitted;
    handoff_token_logprob(next, emitted);
    next = "candidate-2";  // grow_step's result must not replace the score emitted with candidate 1.
    check(emitted == "candidate-1");
    handoff_token_logprob(next, emitted);
    check(emitted == "candidate-2");
    Request r;
    check(parse_request("S_LP 0 1 0", r) && r.kind == Request::Kind::logprobs && r.logprobs_top_k == 0);
    check(parse_request("S_LP 3 1 20", r) && r.logprobs_top_k == 20);
    for (const char* bad : {"S_LP 0 1 -1", "S_LP 0 1 21", "S_LP 0 1", "S_LP 0 1 1 2", "S_LP 0 1 1 "})
        check(!parse_request(bad, r));
    Fake old;
    std::istringstream old_in("S_LP 0 1 0\nS_QUIT\n");
    std::ostringstream old_out;
    check(pump(old_in, old_out, old, 8, 4, 256) == Status::quit);
    check(old_out.str().find("S_ERR invalid_request\n") != std::string::npos);
    FakeLogprobs fake;
    std::istringstream in(
        "S_NEW 0\nS_LP 0 2 0\nS_LP 0 1 20\nS_CFG 0 1 0 0 0 1 0 1 0 1 0 0\nS_BIAS 0 1 1:2\n"
        "S_RUN 0 1 2 1\nS_NEXT 0 1\nS_NEXT 0 1\nS_NEXT 0 1\nS_FINISH 0 1\n"
        "S_RUN 0 1 1 1\nS_NEXT 0 1\nS_NEXT 0 1\nS_FINISH 0 1\n"
        "S_BIAS 0 1 1:2\nS_CFG 0 1 0 0 0 1 0 1 0 1 0 0\nS_LP 0 1 0\n"
        "S_RUN 0 1 1 1\nS_NEXT 0 1\nS_NEXT 0 1\nS_FINISH 0 1\n"
        "S_LP 0 1 0\nS_RUN 0 1 1 1\nS_NEXT 0 1\nS_NEXT 0 1\nS_FINISH 0 1\nS_QUIT\n");
    std::ostringstream out;
    check(pump(in, out, fake, 8, 4, 256) == Status::quit);
    check(out.str().find("S_ERR stale\n") != std::string::npos);
    check(out.str().find("S_T 0 1 0\nS_LP 0 1 -0.100000 0:-0.100000\n"
                         "S_T 0 1 0\nS_LP 0 1 -0.200000 0:-0.200000\n") != std::string::npos);
    check(out.str().find("S_DONE 0 1 1 0 2 3\nS_ACCEPT 0 1\nS_POLL 0 1\nS_POLL 0 1\n"
                         "S_T 0 1 0\nS_DONE 0 1 1 0 1 2\n") != std::string::npos);
    check(out.str().find("S_LP 0 1\nS_ACCEPT 0 1\n") != std::string::npos);
    check(out.str().find("S_T 0 1 0\nS_LP 0 1 -0.100000\nS_DONE 0 1 1 0 1 2\n") != std::string::npos);
}

void bias_protocol() {
    Request r;
    check(parse_request("S_BIAS 0 1 1:2.5,3:-100", r) && r.kind == Request::Kind::logit_bias &&
          r.bias_clause == "1:2.5,3:-100");
    for (const char* s : {"S_BIAS 0 1", "S_BIAS 0 1 ", "S_BIAS 0 1 1:2 3:4", "S_BIAS 0 1 1:2\t",
                          "S_BIAS 0 1 1:", "S_BIAS 0 1 :2", "S_BIAS 0 1 1:2,", "S_BIAS 0 1 x:2"})
        check(!parse_request(s, r));
    Fake old;
    std::istringstream old_in("S_BIAS 0 1 1:2\nS_QUIT\n");
    std::ostringstream old_out;
    check(pump(old_in, old_out, old, 8, 4, 256) == Status::quit);
    check(old_out.str().find("S_ERR invalid_request\n") != std::string::npos);

    FakeBias fake;
    std::istringstream in(
        "S_NEW 0\nS_BIAS 0 2 1:2\nS_BIAS 0 1 4:2\nS_BIAS 0 1 1:2,1:3\n"
        "S_BIAS 0 1 1:101\nS_BIAS 0 1 0:-100,1:-100,2:-100,3:-100\n"
        "S_BIAS 0 1 1:2\nS_RUN 0 1 1 1\nS_NEXT 0 1\nS_NEXT 0 1\nS_FINISH 0 1\n"
        "S_RUN 0 1 1 1\nS_NEXT 0 1\nS_NEXT 0 1\nS_FINISH 0 1\n"
        "S_CFG 0 1 0 0 0 1 0 1 0 1 0 0\nS_BIAS 0 1 2:3\nS_RUN 0 1 1 1\nS_NEXT 0 1\nS_NEXT 0 1\nS_FINISH 0 1\n"
        "S_BIAS 0 1 2:3\nS_CFG 0 1 0 0 0 1 0 1 0 1 0 0\nS_RUN 0 1 1 1\nS_NEXT 0 1\nS_NEXT 0 1\nS_FINISH 0 1\n"
        "S_BIAS 0 1 1:2\nS_DROP 0 1\nS_NEW 0\nS_RUN 0 2 1 1\nS_NEXT 0 2\nS_NEXT 0 2\nS_FINISH 0 2\nS_QUIT\n");
    std::ostringstream out;
    check(pump(in, out, fake, 8, 4, 256) == Status::quit);
    check(fake.run_bias == std::vector<bool>({true, false, true, true, false}));
    check(out.str().find("S_ERR stale\n") != std::string::npos);
    size_t errors = 0, pos = 0;
    while ((pos = out.str().find("S_ERR invalid_request\n", pos)) != std::string::npos) { ++errors; ++pos; }
    check(errors == 4);
}

void sampling_frame_before_a_live_lease_is_refused_as_stale() {
    FakeSampling fake;
    std::istringstream input("S_CFG 0 1 7 0.7 40 0.9 0.05 2 64 1.1 -0.2 0.3\nS_QUIT\n");
    std::ostringstream output;
    check(pump(input, output, fake, 8, 100, 256) == Status::quit);
    check(output.str() == "S_READY 1 4 1048576 262144\nS_ERR stale\nS_BYE\n");
    check(fake.seen.empty() && fake.prefilled == 0 && fake.decoded == 0);
}
}

int main() {
    partial_prefill_natural_ack_and_quit();
    capacity_rejects_prompt_plus_requested_before_backend_work();
    exact_reuse_and_early_finish_reports_occupancy();
    decode_cancel_clears_only_target_generation();
    final_token_cancel_continues_to_next_lifecycle_frame();
    incomplete_prefill_is_fatal_without_decode();
    malformed_control_is_fatal_without_extra_device_work();
    reused_prefix_cannot_exceed_prompt();
    initial_decode_cancel_and_reused_bounds();
    parser_is_strict_and_counts_prompt();
    picture_frame_on_a_text_only_backend_is_a_named_refusal();
    sampling_frame_parses_the_clause_and_refuses_what_is_out_of_range();
    sampling_frame_on_a_backend_without_sampling_is_a_named_refusal();
    sampling_frame_reaches_a_backend_that_has_it();
    sampling_frame_before_a_live_lease_is_refused_as_stale();
    bias_protocol();
    bias_reuse_guard();
    logprobs_protocol();
}
