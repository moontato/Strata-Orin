#include "strata/program/orin_shared_serve.hpp"

#include <cassert>
#include <sstream>
#include <string>
#include <vector>

namespace {
using namespace strata::program::orin_shared_serve;

struct Fake {
    uint64_t current[4]{};
    std::vector<std::string> events;
    std::vector<int64_t> committed;
    uint32_t prompt_tokens = 0;
    uint32_t prefilled = 0;
    uint32_t decoded = 0;
    uint32_t decode_limit = 2;
    bool cancel_cleared = false;
    bool shutdown = false;
    Decode decode_stop = Decode::token;

    bool create(uint32_t slot, uint64_t& generation) {
        generation = ++current[slot];
        events.push_back("create:" + std::to_string(slot));
        return true;
    }
    bool drop(uint32_t slot, uint64_t generation) {
        if (current[slot] != generation) return false;
        current[slot] = 0;
        events.push_back("drop:" + std::to_string(slot));
        return true;
    }
    bool preflight(uint32_t slot, uint64_t generation, uint32_t max_new, std::string_view prompt,
                   uint32_t capacity, int64_t, Error& error, uint32_t& reused) {
        if (current[slot] != generation) { error = Error::stale; return false; }
        if (max_new > capacity) { error = Error::capacity; return false; }
        prompt_tokens = 1;
        for (char c : prompt) if (c == ',') ++prompt_tokens;
        if (prompt_tokens + max_new > capacity) { error = Error::capacity; return false; }
        if (prompt == "bad") { error = Error::invalid_request; return false; }
        reused = 0;
        prefilled = 0;
        decoded = 0;
        events.push_back("preflight:" + std::to_string(slot));
        return true;
    }
    bool prefill_unit(uint32_t slot, uint64_t, std::string_view, uint32_t, bool& completed) {
        ++prefilled;
        events.push_back("prefill:" + std::to_string(slot));
        completed = prefilled == prompt_tokens;
        return true;
    }
    bool decode(uint32_t slot, uint64_t, int64_t& token, Decode& result) {
        if (decoded < decode_limit) {
            token = 30 + decoded++;
            committed.push_back(token);
            result = Decode::token;
        } else {
            result = decode_stop;
        }
        events.push_back("decode:" + std::to_string(slot));
        return true;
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

void happy_and_quit() {
    Fake fake;
    std::istringstream input("S_NEW 1\nS_RUN 1 1 2 10,11\nS_NEXT 1 1\nS_NEXT 1 1\nS_NEXT 1 1\nS_NEXT 1 1\nS_QUIT\n");
    std::ostringstream output;
    const auto status = pump(input, output, fake, 8, 100, 256);
    check(status == Status::quit);
    check(output.str() == "S_READY 1 4 524288 262144\nS_NEW 1 1\nS_ACCEPT 1 1\nS_POLL 1 1\nS_POLL 1 1\nS_T 1 1 30\nS_T 1 1 31\nS_DONE 1 1\nS_BYE\n");
    check(fake.prefilled == 2 && fake.decoded == 2 && fake.shutdown);
    check(fake.current[1] == 1 && fake.current[0] == 0);
}

void capacity_preflight_does_not_stream() {
    Fake fake;
    std::istringstream input("S_NEW 0\nS_RUN 0 1 8 1\nS_QUIT\n");
    std::ostringstream output;
    check(pump(input, output, fake, 8, 100, 256) == Status::quit);
    check(output.str().find("S_ERR capacity\n") != std::string::npos);
    check(output.str().find("S_ACCEPT") == std::string::npos);
    check(fake.events.size() == 1 && fake.events[0] == "create:0");
}

void cancellation_clears_generation_and_stops() {
    Fake fake;
    std::istringstream input("S_NEW 2\nS_RUN 2 1 2 10,11\nS_NEXT 2 1\nS_CANCEL 2 1\n");
    std::ostringstream output;
    check(pump(input, output, fake, 8, 100, 256) == Status::idle_eof);
    check(fake.cancel_cleared && fake.current[2] == 0);
    check(output.str().find("S_CANCELLED 2 1\n") != std::string::npos);
    check(output.str().find("S_T 2 1") == std::string::npos);
}

void fatal_controls_and_malformed_lines() {
    Fake fake;
    std::istringstream input("S_NEW 0\nS_RUN 0 1 1 2\nS_NEXT 1 1\n");
    std::ostringstream output;
    check(pump(input, output, fake, 8, 100, 256) == Status::fatal);
    Fake malformed;
    std::istringstream bad("S_NEW 0 extra\n");
    std::ostringstream bad_out;
    check(pump(bad, bad_out, malformed, 8, 100, 256) == Status::idle_eof);
    check(bad_out.str() == "S_READY 1 4 524288 262144\nS_ERR invalid_request\n");
}

void stale_and_oversize_fail_before_work() {
    Fake fake;
    std::istringstream stale("S_RUN 0 9 1 1\n");
    std::ostringstream stale_out;
    check(pump(stale, stale_out, fake, 8, 100, 256) == Status::idle_eof);
    check(stale_out.str().find("S_ERR stale\n") != std::string::npos);
    Fake oversized;
    std::istringstream oversized_input("S_NEW 0\nS_NEW 0\n");
    std::ostringstream oversized_out;
    check(pump(oversized_input, oversized_out, oversized, 8, 100, 4) == Status::idle_eof);
    check(oversized_out.str() == "S_READY 1 4 524288 262144\nS_ERR invalid_request\nS_ERR invalid_request\n");
}

void decode_cancellation_clears_generation() {
    Fake fake;
    std::istringstream input("S_NEW 0\nS_RUN 0 1 2 10\nS_NEXT 0 1\nS_CANCEL 0 1\n");
    std::ostringstream output;
    check(pump(input, output, fake, 8, 100, 256) == Status::idle_eof);
    check(fake.cancel_cleared && fake.current[0] == 0 && fake.committed.empty());
    check(output.str().find("S_T 0 1 30\n") != std::string::npos);
    check(output.str().find("S_CANCELLED 0 1\n") != std::string::npos);
    check(output.str().find("S_DONE") == std::string::npos);
}

void stop_retains_committed_tokens() {
    Fake fake;
    fake.decode_limit = 1;
    fake.decode_stop = Decode::stop;
    std::istringstream input("S_NEW 3\nS_RUN 3 1 3 10\nS_NEXT 3 1\nS_FINISH 3 1\n");
    std::ostringstream output;
    check(pump(input, output, fake, 8, 100, 256) == Status::idle_eof);
    check(output.str().find("S_T 3 1 30\nS_DONE 3 1\n") != std::string::npos);
    check(fake.decoded == 1 && fake.committed == std::vector<int64_t>{30});
}

void parser_is_strict() {
    Request request;
    check(parse_request("S_QUIT", request) && request.kind == Request::Kind::quit);
    check(!parse_request("S_QUIT ", request));
    check(!parse_request("S_NEW 0 extra", request));
    check(!parse_request("S_RUN 0 1 2 ", request));
    check(!parse_request("S_RUN 0 1 2 1 2", request));
}
}

int main() {
    happy_and_quit();
    capacity_preflight_does_not_stream();
    cancellation_clears_generation_and_stops();
    fatal_controls_and_malformed_lines();
    stale_and_oversize_fail_before_work();
    decode_cancellation_clears_generation();
    stop_retains_committed_tokens();
    parser_is_strict();
}
