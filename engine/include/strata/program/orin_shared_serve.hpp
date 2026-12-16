// Host-only serialized protocol core for the shared Orin serving adapter.
#pragma once

#include "strata/program/orin_four_slot_probe.hpp"

#include <cstdint>
#include <istream>
#include <ostream>
#include <string>
#include <string_view>

namespace strata::program::orin_shared_serve {

enum class Status { quit, idle_eof, fatal };
enum class Error { stale, prefix, capacity, invalid_request };
struct Request {
    enum class Kind { invalid, quit, create, drop, run } kind = Kind::invalid;
    uint32_t slot = 0;
    uint64_t generation = 0;
    uint32_t max_new = 0;
    uint32_t prompt_tokens = 0;
    // Views the parser's bounded line; valid only until the next line is read.
    std::string_view prompt_csv;
};

inline bool parse_request(std::string_view line, Request& out) {
    out = {};
    if (line == "S_QUIT") { out.kind = Request::Kind::quit; return true; }
    auto field = [&line](std::string_view& value) {
        const auto pos = line.find(' ');
        if (pos == 0) return false;
        if (pos == line.npos) {
            value = line;
            line = {};
            return !value.empty();
        }
        value = line.substr(0, pos);
        line.remove_prefix(pos + 1);
        return !value.empty() && !line.empty() && line.front() != ' ';
    };
    std::string_view op, slot, generation;
    if (!field(op) || !field(slot) || !orin_four_slot::number(slot, out.slot) || out.slot >= 4) return false;
    if (op == "S_NEW") {
        if (!line.empty()) return false;
        out.kind = Request::Kind::create;
        return true;
    }
    if (!field(generation) || !orin_four_slot::number(generation, out.generation) || !out.generation) return false;
    if (op == "S_DROP") {
        if (!line.empty()) return false;
        out.kind = Request::Kind::drop;
        return true;
    }
    std::string_view count;
    if (op != "S_RUN" || !field(count) || !orin_four_slot::number(count, out.max_new) || !out.max_new || line.empty()) return false;
    out.prompt_csv = line;
    for (std::string_view token = line;;) {
        const auto comma = token.find(',');
        int64_t value = -1;
        if (!orin_four_slot::number(token.substr(0, comma), value) || value < 0 ||
            out.prompt_tokens == UINT32_MAX) return false;
        ++out.prompt_tokens;
        if (comma == token.npos) break;
        token.remove_prefix(comma + 1);
    }
    out.kind = Request::Kind::run;
    return true;
}

inline bool valid_error(Error error) {
    return error == Error::stale || error == Error::prefix || error == Error::capacity || error == Error::invalid_request;
}

inline const char* error_name(Error error) {
    switch (error) {
        case Error::stale: return "stale";
        case Error::prefix: return "prefix";
        case Error::capacity: return "capacity";
        case Error::invalid_request: return "invalid_request";
    }
    return "invalid_request";
}

inline bool write_line(std::ostream& output, const std::string& line) {
    output << line << '\n';
    output.flush();
    return static_cast<bool>(output);
}

inline bool read_bounded(std::istream& input, std::string& line, size_t limit) {
    if (!orin_four_slot::read_line(input, line, limit)) return false;
    // read_line returns an empty line for both a valid empty frame and overflow.
    // Empty frames are invalid at this protocol boundary.
    return !line.empty();
}

// Backend adapter signatures are: create(slot, generation_out), drop(slot, gen),
// preflight(slot, gen, max_new, prompt_csv, capacity, vocab, error_out, reused_out),
// prefill_unit(slot, gen, prompt_csv, completed_out), decode(slot, gen,
// token_out), finish_run(slot, gen, occupied), cancel_generation(slot, gen),
// and shutdown_fence().
// create/drop mutate only the named slot. preflight validates generation, prefix,
// and total prompt+output capacity atomically and initializes run state before
// returning true; it must not mutate another slot. prompt_csv is a view into the
// stable top-level line and avoids a duplicate prompt allocation. prefill_unit
// performs exactly one bounded, committed unit. decode commits at most one token.
// cancel_generation clears, fences, and drops that generation; shutdown_fence
// drains all backend work. All methods return false/failure on error.
template<class Backend>
Status pump(std::istream& input, std::ostream& output, Backend& backend,
           uint32_t capacity, int64_t vocab, size_t line_limit) {
    if (!write_line(output, "S_READY 1 4 524288 262144")) return Status::fatal;
    std::string line;
    std::string control_line;
    for (;;) {
        if (!orin_four_slot::read_line(input, line, line_limit)) return Status::idle_eof;
        if (line.empty()) {
            if (!write_line(output, "S_ERR invalid_request")) return Status::fatal;
            continue;
        }
        Request request;
        if (!parse_request(line, request)) {
            if (!write_line(output, "S_ERR invalid_request")) return Status::fatal;
            continue;
        }
        if (request.kind == Request::Kind::quit) {
            if (!backend.shutdown_fence() || !write_line(output, "S_BYE")) return Status::fatal;
            return Status::quit;
        }
        if (request.kind == Request::Kind::create) {
            uint64_t generation = 0;
            if (!backend.create(request.slot, generation) || !generation ||
                !write_line(output, "S_NEW " + std::to_string(request.slot) + " " + std::to_string(generation))) return Status::fatal;
            continue;
        }
        if (request.kind == Request::Kind::drop) {
            if (!backend.drop(request.slot, request.generation) ||
                !write_line(output, "S_DROP " + std::to_string(request.slot) + " " + std::to_string(request.generation))) return Status::fatal;
            continue;
        }

        if (request.prompt_tokens > capacity || request.max_new > capacity - request.prompt_tokens) {
            if (!write_line(output, "S_ERR capacity")) return Status::fatal;
            continue;
        }
        Error error = Error::invalid_request;
        uint32_t reused = 0;
        if (!backend.preflight(request.slot, request.generation, request.max_new, request.prompt_csv,
                               capacity, vocab, error, reused)) {
            if (!valid_error(error) || !write_line(output, std::string("S_ERR ") + error_name(error))) return Status::fatal;
            continue;
        }
        if (reused > request.prompt_tokens) {
            if (!write_line(output, "S_ERR prefix")) return Status::fatal;
            continue;
        }
        if (!write_line(output, "S_ACCEPT " + std::to_string(request.slot) + " " + std::to_string(request.generation))) return Status::fatal;
        bool cancelled = false;
        bool prefill_completed = reused == request.prompt_tokens;
        for (uint32_t unit = reused; unit < request.prompt_tokens; ++unit) {
            if (!write_line(output, "S_POLL " + std::to_string(request.slot) + " " + std::to_string(request.generation)) ||
                !read_bounded(input, control_line, line_limit)) return Status::fatal;
            const std::string expected_next = "S_NEXT " + std::to_string(request.slot) + " " + std::to_string(request.generation);
            const std::string expected_cancel = "S_CANCEL " + std::to_string(request.slot) + " " + std::to_string(request.generation);
            if (control_line == expected_cancel) {
                if (!backend.cancel_generation(request.slot, request.generation) ||
                    !write_line(output, "S_CANCELLED " + std::to_string(request.slot) + " " + std::to_string(request.generation))) return Status::fatal;
                cancelled = true;
                break;
            }
            if (control_line != expected_next) return Status::fatal;
            bool completed = false;
            if (!backend.prefill_unit(request.slot, request.generation, request.prompt_csv, completed)) return Status::fatal;
            if (completed) { prefill_completed = true; break; }
        }
        if (cancelled) continue;
        if (!prefill_completed) return Status::fatal;
        // Even a fully reused prompt must be explicitly released for decode.
        if (!write_line(output, "S_POLL " + std::to_string(request.slot) + " " + std::to_string(request.generation)) ||
            !read_bounded(input, control_line, line_limit)) return Status::fatal;
        const std::string decode_next = "S_NEXT " + std::to_string(request.slot) + " " + std::to_string(request.generation);
        const std::string decode_cancel = "S_CANCEL " + std::to_string(request.slot) + " " + std::to_string(request.generation);
        if (control_line == decode_cancel) {
            if (!backend.cancel_generation(request.slot, request.generation) ||
                !write_line(output, "S_CANCELLED " + std::to_string(request.slot) + " " + std::to_string(request.generation))) return Status::fatal;
            continue;
        }
        if (control_line != decode_next) return Status::fatal;
        uint32_t produced = 0;
        bool terminal = false;
        bool decode_cancelled = false;
        while (produced < request.max_new) {
            int64_t token = 0;
            if (!backend.decode(request.slot, request.generation, token) || token < 0 || token >= vocab ||
                !write_line(output, "S_T " + std::to_string(request.slot) + " " + std::to_string(request.generation) + " " + std::to_string(token))) return Status::fatal;
            ++produced;
            if (!read_bounded(input, control_line, line_limit)) return Status::fatal;
            const std::string expected_next = "S_NEXT " + std::to_string(request.slot) + " " + std::to_string(request.generation);
            const std::string expected_cancel = "S_CANCEL " + std::to_string(request.slot) + " " + std::to_string(request.generation);
            const std::string expected_finish = "S_FINISH " + std::to_string(request.slot) + " " + std::to_string(request.generation);
            if (control_line == expected_cancel) {
                if (!backend.cancel_generation(request.slot, request.generation) ||
                    !write_line(output, "S_CANCELLED " + std::to_string(request.slot) + " " + std::to_string(request.generation))) return Status::fatal;
                decode_cancelled = true;
                break;
            }
            if (control_line == expected_finish) { terminal = true; break; }
            if (control_line != expected_next) return Status::fatal;
        }
        if (decode_cancelled) continue;
        if (produced == request.max_new) terminal = true;
        const uint32_t occupied = request.prompt_tokens + produced;
        if (!terminal || !backend.finish_run(request.slot, request.generation, occupied) ||
            !write_line(output, "S_DONE " + std::to_string(request.slot) + " " + std::to_string(request.generation) + " " +
                        std::to_string(request.prompt_tokens) + " " + std::to_string(reused) + " " +
                        std::to_string(produced) + " " + std::to_string(occupied))) return Status::fatal;
    }
}

} // namespace strata::program::orin_shared_serve
