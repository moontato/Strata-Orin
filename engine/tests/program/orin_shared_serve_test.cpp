#include "strata/program/orin_shared_serve.hpp"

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
    check(output.str() == "S_READY 1 4 524288 262144\nS_NEW 1 1\nS_ACCEPT 1 1\nS_POLL 1 1\nS_POLL 1 1\nS_T 1 1 30\nS_T 1 1 31\nS_DONE 1 1 2 1 2 4\nS_BYE\n");
    check(fake.prefilled == 1 && fake.decoded == 2 && fake.shutdown);
    check(fake.current[1] == 1 && fake.current[0] == 0);
}

void capacity_rejects_prompt_plus_requested_before_backend_work() {
    Fake fake;
    std::istringstream input("S_NEW 0\nS_RUN 0 1 2 1,2,3\nS_QUIT\n");
    std::ostringstream output;
    check(pump(input, output, fake, 4, 100, 256) == Status::quit);
    check(output.str() == "S_READY 1 4 524288 262144\nS_NEW 0 1\nS_ERR capacity\nS_BYE\n");
    check(fake.events.size() == 1 && fake.events[0] == "create:0");
}

void exact_reuse_and_early_finish_reports_occupancy() {
    Fake fake;
    fake.reused = 2;
    std::istringstream input("S_NEW 3\nS_RUN 3 1 3 10,11\nS_NEXT 3 1\nS_FINISH 3 1\nS_QUIT\n");
    std::ostringstream output;
    check(pump(input, output, fake, 8, 100, 256) == Status::quit);
    check(output.str() == "S_READY 1 4 524288 262144\nS_NEW 3 1\nS_ACCEPT 3 1\nS_POLL 3 1\nS_T 3 1 30\nS_DONE 3 1 2 2 1 3\nS_BYE\n");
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
    check(output.str() == "S_READY 1 4 524288 262144\nS_NEW 0 1\nS_ACCEPT 0 1\nS_POLL 0 1\nS_POLL 0 1\nS_T 0 1 30\nS_CANCELLED 0 1\nS_NEW 0 2\nS_BYE\n");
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
    check(output.str() == "S_READY 1 4 524288 262144\nS_NEW 0 1\nS_ERR prefix\nS_BYE\n");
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
    check(output.str() == "S_READY 1 4 524288 262144\nS_NEW 0 1\nS_ERR invalid_request\nS_ERR invalid_request\nS_BYE\n");
    check(fake.prefilled == 0 && fake.decoded == 0);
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
}
