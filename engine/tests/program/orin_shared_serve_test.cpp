#include "strata/program/orin_shared_serve.hpp"
#include "strata/core/logit_bias.hpp"
#include "strata/kernels/sampler.hpp"
#include "strata/program/orin_shared_serve_checkpoints.hpp"
#include "strata/program/orin_shared_serve_window.hpp"
#ifdef STRATA_TEST_CUDA_STANDIN
#include "strata/program/orin_shared_serve_cuda.hpp"
#endif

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

struct FakeStats : Fake {
    bool enabled = true;
    uint64_t proposed = 0, accepted = 0;
    bool draft_stats(uint64_t& p, uint64_t& a) const {
        if (!enabled) return false;
        p = proposed; a = accepted; return true;
    }
};

void penalty_prompt_tail_rows() {
    using strata::kernels::penalty_rows;
    const int32_t prompt = 91, reply[] = {17, 18, 19};
    int32_t rows[9]{};
    // First pick: feed the last prompt token once, not also as tail.
    penalty_rows(nullptr, 0, &prompt, 1, 3, rows);
    check(rows[0] == -1 && rows[1] == -1 && rows[2] == 91);
    // A later T=1 row and a T=3 verifier window use the same saved tail.
    const int32_t tail[] = {91};
    penalty_rows(tail, 1, reply, 3, 3, rows);
    check(rows[0] == -1 && rows[1] == 91 && rows[2] == 17);
    check(rows[3] == 91 && rows[4] == 17 && rows[5] == 18);
    check(rows[6] == 17 && rows[7] == 18 && rows[8] == 19);
}

void draft_stats_wire() {
    for (int mode = 0; mode != 3; ++mode) {
        FakeStats fake;
        fake.reused = 2;
        fake.enabled = mode != 0;
        fake.proposed = mode == 2 ? 2 : 0;
        std::istringstream input("S_NEW 3\nS_RUN 3 1 3 10,11\nS_NEXT 3 1\nS_FINISH 3 1\nS_QUIT\n");
        std::ostringstream output;
        check(pump(input, output, fake, 8, 100, 256) == Status::quit);
        const std::string suffix = mode == 0 ? "\n" : mode == 1 ? " 0 0\n" : " 2 0\n";
        check(output.str().find("S_DONE 3 1 2 2 1 3" + suffix) != std::string::npos);
    }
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

    // Sampling or penalty changes must also bypass exact full-prompt reuse (cells == prompt.size()).
    auto sp = greedy_serving_sampling();
    check(!serving_sampling_alters_draw(sp));
    sp.temperature = 0.7f; sp.greedy = false;
    check(serving_sampling_alters_draw(sp));
    sp = greedy_serving_sampling(); sp.penalty_last_n = 16; sp.penalty_repeat = 1.1f;
    check(serving_sampling_alters_draw(sp));
    sp = greedy_serving_sampling(); sp.penalty_last_n = 16;
    check(!serving_sampling_alters_draw(sp));

    full.next_biased = false;
    full.next_sampled = false;
    manager.insert(0, full);
    check(select_serving_reuse(nullptr, 0, prompt, 4, 4, true, false, false, selected, false, true, false) == ServingReuse::refused);
    check(select_serving_reuse(nullptr, 0, prompt, 4, 4, true, false, false, selected, false, false, true) == ServingReuse::refused);
    check(select_serving_reuse(&manager, 0, prompt, 4, 4, true, false, false, selected, false, true, false) ==
          ServingReuse::checkpoint && selected.cells == 3);
    check(select_serving_reuse(&manager, 0, prompt, 4, 4, true, false, false, selected, false, false, true) ==
          ServingReuse::checkpoint && selected.cells == 3);
    check(select_serving_reuse(nullptr, 0, prompt, 3, 3, true, false, false, selected, false, true, true) == ServingReuse::exact);
    check(select_serving_reuse(&manager, 0, prompt, 6, 6, false, false, false, selected, false, true, false) ==
          ServingReuse::checkpoint && selected.cells == 3);
    full.next_sampled = true;
    manager.insert(0, full);
    check(select_serving_reuse(&manager, 0, prompt, 6, 6, false, false, false, selected, false, false, false) ==
          ServingReuse::checkpoint && selected.cells == 3);
    ServingCheckpointManager only_full_sampled(1, ServingCheckpointConfig{true, 1, 3, 1, -1});
    only_full_sampled.insert(0, full);
    check(select_serving_reuse(&only_full_sampled, 0, prompt, 6, 6, false, false, false, selected, false, false, false) ==
          ServingReuse::refused);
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

struct WindowWireBackend : FakeLogprobs {
    MtpPendingWindow window;
    std::string emitted;
    int verify_calls = 0, committed_rows = 0;
    uint32_t final_occupied = 0;
    bool decode(uint32_t, uint64_t, int64_t& token) {
        if (!window.active()) {
            const int64_t input[] = {30, 31, 32, 33};
            const int64_t output[] = {31, 32, 33, 34};
            const std::string lp[] = {"-0.2", "-0.3", "-0.4", "-0.5"};
            ++verify_calls;
            if (!window.open(prompt_tokens, input, output, 4, "-0.1", lp)) return false;
        }
        MtpPendingWindow::Emission e;
        if (!window.take(e)) return false;
        token = e.token;
        emitted = e.logprob;
        ++decoded;
        return true;
    }
    bool token_logprob(uint32_t slot, uint64_t gen, std::string& clause) const {
        if (current[slot] != gen || k[slot] < 0) return false;
        clause = emitted;
        return true;
    }
    bool finish_run(uint32_t slot, uint64_t gen, uint32_t occupied) {
        committed_rows = window.consumed();
        final_occupied = occupied;
        if (window.occupied() != occupied) return false;
        window.clear();
        return FakeLogprobs::finish_run(slot, gen, occupied);
    }
    bool cancel_generation(uint32_t slot, uint64_t gen) {
        window.clear();
        return Fake::cancel_generation(slot, gen);
    }
};

void mtp_pending_wire_loop() {
    WindowWireBackend backend;
    std::istringstream in("S_NEW 0\nS_LP 0 1 0\nS_RUN 0 1 4 10\n"
                          "S_NEXT 0 1\nS_NEXT 0 1\nS_NEXT 0 1\nS_FINISH 0 1\nS_QUIT\n");
    std::ostringstream out;
    check(pump(in, out, backend, 8, 100, 256) == Status::quit);
    check(backend.verify_calls == 1 && backend.committed_rows == 2 && backend.final_occupied == 3);
    check(out.str().find("S_T 0 1 30\nS_LP 0 1 -0.1\nS_T 0 1 31\nS_LP 0 1 -0.2\n"
                         "S_DONE 0 1 1 0 2 3\n") != std::string::npos);
    WindowWireBackend cancelled;
    std::istringstream cancel_in("S_NEW 0\nS_LP 0 1 0\nS_RUN 0 1 4 10\n"
                                 "S_NEXT 0 1\nS_NEXT 0 1\nS_CANCEL 0 1\nS_QUIT\n");
    std::ostringstream cancel_out;
    check(pump(cancel_in, cancel_out, cancelled, 8, 100, 256) == Status::quit);
    check(cancelled.verify_calls == 1 && cancelled.cancel_cleared && !cancelled.window.active());
    check(cancel_out.str().find("S_CANCELLED 0 1\n") != std::string::npos);
    check(cancel_out.str().find("S_DONE") == std::string::npos);
}

void mtp_pending_window_bookkeeping() {
    MtpPendingWindow pending;
    MtpPendingWindow::Emission emission;
    const int64_t win[] = {12, 13, 14, 15};
    const int64_t out[] = {13, 14, 99, 42};
    const std::string lp[] = {"row-0", "row-1", "row-2", "row-3"};
    check(!pending.open(7, win, out, 1, "prior", lp));
    check(pending.open(7, win, out, 4, "prior", lp));
    check(!pending.open(7, win, out, 4, "prior", lp));
    check(pending.width() == 4 && pending.accepted() == 3 && pending.consumed() == 0);
    check(pending.take(emission) && emission.token == 12 && emission.next == 13 &&
          emission.logprob == "prior" && emission.next_logprob == "row-0");
    check(pending.take(emission) && emission.token == 13 && emission.next == 14 &&
          emission.logprob == "row-0" && emission.next_logprob == "row-1");
    // An early finish must commit exactly two rows, not the three accepted rows.
    check(pending.consumed() == 2 && pending.occupied() == 9 && !pending.exhausted());
    check(pending.take(emission) && emission.token == 14 && emission.next == 99 &&
          emission.logprob == "row-1" && emission.next_logprob == "row-2");
    check(pending.exhausted() && !pending.take(emission) && pending.occupied() == 10);
    pending.clear();
    check(!pending.active() && pending.consumed() == 0);
    // A cancellation discards the unconsumed rows as well.
    check(pending.open(3, win, out, 4, "", nullptr));
    check(pending.take(emission));
    pending.clear();
    check(!pending.take(emission) && !pending.active());
    check(!mtp_may_propose(true, true, false, true, 4));
    check(mtp_may_propose(true, true, true, true, 4));
    check(!mtp_may_propose(true, false, true, false, 4));
    check(!mtp_may_propose(true, true, true, false, 1));
    check(!mtp_may_propose(false, true, true, false, 4));
}

void mtp_checkpoint_residual_accounting() {
    ServingCheckpointRecord record;
    record.cells = 4;
    record.ids = {10, 11, 12, 13};
    record.pages = {7};
    const size_t without_residual = record.bytes();
    check(record.mtp_last_R.empty());
    record.mtp_last_R.assign(8192, 1.25f);
    check(record.bytes() == without_residual + record.mtp_last_R.capacity() * sizeof(float));

    ServingCheckpointConfig config;
    config.enabled = true;
    ServingCheckpointManager checkpoints(4, config);
    checkpoints.insert(0, std::move(record));
    const auto* saved = checkpoints.record(0, 4);
    check(saved && saved->mtp_last_R.size() == 8192 && saved->mtp_last_R.back() == 1.25f);
    checkpoints.record_restored(0, 4, 8);
    saved = checkpoints.record(0, 4);
    check(saved && saved->mtp_last_R.size() == 8192 && saved->mtp_last_R.front() == 1.25f);
    checkpoints.reset(0);
    check(checkpoints.record(0, 4) == nullptr);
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

#ifdef STRATA_TEST_CUDA_STANDIN
void adapter_mtp_window_case(int consumed, bool cancel, bool sampled = false, bool biased = false,
                             int checkpoint_mode = 0, bool sampled_q = false) {
    namespace sc = strata::program::orin_shared_serve_cuda;
    sc::Pool pool({64, 32, 4});
    std::array<sc::SessionState, 4> sessions{};
    std::array<sc::SessionState*, 4> views{};
    std::array<strata::core::QsaState, 4> qsa{};
    std::array<std::vector<int32_t>, 4> maps;
    for (unsigned i = 0; i < 4; ++i) {
        views[i] = &sessions[i];
        sessions[i].qsa_alloc = 1;
        sessions[i].qsa_states = &qsa[i];
        maps[i].assign(8, -1);
        qsa[i].page_table = maps[i].data();
        qsa[i].n_pages = 8;
        qsa[i].n_slots = pool.physical_page_count();
    }
    auto reset = [](uint32_t, sc::SessionState&) { return true; };
    auto prefill = [](uint32_t, sc::SessionState&, const int64_t*, size_t, uint32_t) { return true; };
    auto step = [](uint32_t, sc::SessionState&, int64_t token, uint32_t, int64_t& next) {
        next = token + 1; return true;
    };
    auto memory = [](const char*, uint64_t) { return true; };
    uint32_t witnessed_end = 0;
    auto witness = [&](uint32_t, uint64_t, uint32_t, uint32_t end, uint32_t, uint32_t) { witnessed_end = end; };
    sc::Adapter adapter(pool, views, reset, prefill, step, memory, witness);
    check(adapter.enable_logprobs([](uint32_t, int64_t, int, std::string& out) { out = "-0.1"; return true; }));
    check(adapter.enable_sampling([](uint32_t, uint64_t, uint32_t, const strata::kernels::SamplerParams&,
                                     const std::vector<float>&) { return true; }));
    bool ready = false;
    int64_t next = -1;
    std::array<int64_t, 4> last_out{};
    int verify_calls = 0, draft_calls = 0, committed = 0, resets = 0, residual_restores = 0, residual_saves = 0,
        priced_saves = 0, launches = 0, repairs = 0;
    sc::MtpHooks hooks;
    hooks.begin_run = [](uint32_t slot, uint32_t prompt, uint32_t reused, bool) {
        return slot == 0 && prompt > 0 && reused <= prompt;
    };
    hooks.reset_slot = [&](uint32_t) { ready = false; ++resets; return true; };
    hooks.slot_ready = [&](uint32_t) { return ready; };
    hooks.prefill_chunk = [&](uint32_t, const int64_t*, uint32_t, uint32_t) { ready = true; return true; };
    hooks.single_step = [&](uint32_t, int64_t, uint32_t, int64_t n) { ready = true; next = n; return true; };
    hooks.repair_continuation = [&](uint32_t slot, int64_t token, uint32_t reused) {
        check(slot == 0 && reused > 0 && (token == 4 || token == 8));
        ++repairs;
        return true;
    };
    hooks.draft_step = [&](uint32_t, int64_t token, uint32_t pos, bool, bool, int max, int32_t* out, int& n, bool& q) {
        check(token == next && pos >= 2);
        ++draft_calls; n = max; q = sampled_q;
        for (int i = 0; i < n; ++i) out[i] = static_cast<int32_t>(next + i + 1);
        return true;
    };
    hooks.verify_window = [&](uint32_t, sc::SessionState&, const int64_t* win, int width, uint32_t,
                              int64_t* out, bool use_q) {
        check(use_q == (sampled && sampled_q));
        ++verify_calls; for (int i = 0; i < width; ++i) last_out[i] = out[i] = win[i] + 1; return true;
    };
    hooks.commit_window = [&](uint32_t, int n, bool launch, int32_t* drafts, int& nd) {
        if (launch) ++launches;
        committed = n; next = last_out[n - 1]; nd = launch ? 3 : 0;
        for (int i = 0; i < nd; ++i) drafts[i] = static_cast<int32_t>(next + i + 1);
        if (checkpoint_mode == 2) ready = false;
        return true;
    };
    hooks.read_row_logprob = [](uint32_t, int row, int64_t, int, std::string& out) {
        out = "-0." + std::to_string(row + 2); return true;
    };
    hooks.save_checkpoint_residual = [&](uint32_t, std::vector<float>& out) {
        ++residual_saves; out.assign(8, 1.0f); return true;
    };
    hooks.restore_checkpoint_residual = [&](uint32_t, const std::vector<float>& v) {
        check(v.size() == 8); ++residual_restores; ready = true; return true;
    };
    hooks.admit_checkpoint = [&](uint32_t, const sc::SessionState&, uint32_t, uint64_t extra) {
        check(extra == 8 * sizeof(float)); ++priced_saves; return true;
    };
    hooks.checkpoint_residual_bytes = 8 * sizeof(float);
    adapter.set_mtp(std::move(hooks), 4);
    if (checkpoint_mode) {
        ServingCheckpointConfig config{true, 1, 3, 1, checkpoint_mode == 3 ? 2 : -1};
        auto admit = [](uint32_t, const sc::SessionState&, uint32_t) { return true; };
        auto save = [](uint32_t, const sc::SessionState&, const std::vector<int32_t>&,
                       std::vector<uint8_t>&, std::vector<uint8_t>&, std::vector<uint8_t>&,
                       std::vector<uint8_t>&, std::vector<uint8_t>&) { return true; };
        auto restore = [](uint32_t, sc::SessionState&, const std::vector<int32_t>&,
                          const std::vector<uint8_t>&, const std::vector<uint8_t>&,
                          const std::vector<uint8_t>&, const std::vector<uint8_t>&,
                          const std::vector<uint8_t>&, uint64_t) { return true; };
        check(adapter.enable_checkpoints(config, admit, save, restore));
    }
    uint64_t gen = 0;
    check(adapter.create(0, gen));
    Error error = Error::invalid_request;
    std::string reply;
    if (sampled) {
        auto params = greedy_serving_sampling();
        params.temperature = 0.7f;
        check(adapter.apply_sampling(0, gen, params, error, reply));
    }
    if (biased) check(adapter.apply_logit_bias(0, gen, "3:2", 100, error, reply));
    check(adapter.apply_logprobs(0, gen, 0, error, reply));
    uint32_t reused = 99;
    check(adapter.preflight(0, gen, consumed > 4 ? 8 : 4, "1,2", 32, 100, error, reused) && reused == 0);
    bool completed = false;
    check(adapter.prefill_unit(0, gen, "1,2", completed) && !completed);
    check(adapter.prefill_unit(0, gen, "1,2", completed) && completed);
    for (int i = 0; i < consumed; ++i) {
        int64_t token = -1;
        const int fences_before = fake_fences;
        check(adapter.decode(0, gen, token) && token == 3 + i);
        if (i && i < 4) check(fake_fences == fences_before);
        std::string lp;
        check(adapter.token_logprob(0, gen, lp));
        check(lp == (i == 0 ? "-0.1" : "-0." + std::to_string(i + 1)));
    }
    const bool fallback = sampled && (biased || !sampled_q);
    check(verify_calls == (fallback ? 0 : consumed > 4 ? 2 : 1) &&
          launches == (consumed > 4 ? 1 : 0) &&
          pool.allocated_pages() == (fallback ? 1u : consumed > 4 ? 3u : 2u));
    if (consumed > 4) check(draft_calls == 1); // next window used the committed draft cache
    if (cancel) {
        check(adapter.cancel_generation(0, gen));
        check(pool.allocated_pages() == 0 && resets == 2 && committed == 0);
    } else {
        check(adapter.finish_run(0, gen, 2 + consumed));
        check(committed == (fallback ? 0 : consumed > 4 ? consumed - 4 : consumed) &&
              witnessed_end == static_cast<uint32_t>(2 + consumed));
        check(pool.allocated_pages() == (consumed <= 2 ? 1u : 2u));
        if (checkpoint_mode == 3) {
            check(priced_saves == 2 && residual_saves == 2);
            check(adapter.checkpoint_cells(0) == std::vector<uint32_t>({1, 3}));
            check(adapter.drop(0, gen));
        } else if (checkpoint_mode) {
            check(consumed == 1 && priced_saves == 1);
            check(adapter.preflight(0, gen, 1, "1,2,3,4", 32, 100, error, reused) && reused == 3);
            completed = false;
            check(adapter.prefill_unit(0, gen, "1,2,3,4", completed) && completed);
            int64_t token = -1;
            check(adapter.decode(0, gen, token) && token == 5);
            check(adapter.finish_run(0, gen, 5));
            check(adapter.preflight(0, gen, 2, "1,2,3,8", 32, 100, error, reused) && reused == 3);
            completed = false;
            check(adapter.prefill_unit(0, gen, "1,2,3,8", completed) && completed);
            const int before = verify_calls;
            check(adapter.decode(0, gen, token) && token == 9);
            check(verify_calls == before + (checkpoint_mode == 1 ? 1 : 0));
            check(residual_restores == (checkpoint_mode == 1 ? 1 : 0));
            check(repairs == (checkpoint_mode == 1 ? 2 : 0));
            if (checkpoint_mode == 2) check(resets == 2); // missing residual invalidates draft KV
            check(adapter.finish_run(0, gen, 5));
            if (checkpoint_mode == 2) {
                check(adapter.preflight(0, gen, 2, "1,2,3,8,9", 32, 100, error, reused) && reused == 5);
                const int exact_before = verify_calls;
                check(adapter.decode(0, gen, token) && token == 10);
                check(verify_calls == exact_before);
                check(adapter.finish_run(0, gen, 6));
            }
        } else if (!biased) {
            const char* prefix = consumed == 1 ? "1,2,3,9" :
                                 consumed == 3 ? "1,2,3,4,5,9" : "1,2,3,4,5,6,7,9";
            check(adapter.preflight(0, gen, 1, prefix, 32, 100, error, reused));
            check(reused == static_cast<uint32_t>(2 + consumed));
            check(adapter.cancel_generation(0, gen));
        }
    }
}
#endif

int main() {
#ifdef STRATA_TEST_CUDA_STANDIN
    adapter_mtp_window_case(1, false); // contraction releases a page
    adapter_mtp_window_case(3, false); // contraction stays in the same page
    adapter_mtp_window_case(2, true);
    adapter_mtp_window_case(5, false); // full window commits before the next verification
    adapter_mtp_window_case(1, false, true, true); // sampled + bias falls back
    adapter_mtp_window_case(1, false, false, true); // greedy + bias still verifies
    adapter_mtp_window_case(1, false, true, false); // no proposal probabilities also falls back
    adapter_mtp_window_case(5, false, true, false, 0, true); // q-backed sampled windows and cached drafts
    adapter_mtp_window_case(1, false, false, false, 1); // checkpoint residual restored
    adapter_mtp_window_case(1, false, false, false, 2); // empty residual falls back
    adapter_mtp_window_case(1, false, false, false, 3); // turn-boundary residual is saved
#endif
    penalty_prompt_tail_rows();
    draft_stats_wire();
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
    mtp_pending_wire_loop();
    mtp_pending_window_bookkeeping();
    mtp_checkpoint_residual_accounting();
    bias_reuse_guard();
    logprobs_protocol();
}
