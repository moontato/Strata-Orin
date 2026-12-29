// Parsing and prefix checks for the serialized four-slot diagnostic protocol.
#pragma once

#include <algorithm>
#include <charconv>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <istream>
#include <string>
#include <string_view>
#include <vector>

namespace strata::program::orin_four_slot {

[[noreturn]] inline void failstop(const char* reason) {
    std::fprintf(stderr, "strata: four-slot probe fatal: %s\n", reason);
    std::fflush(stderr);
    std::fflush(stdout);
    std::_Exit(1);
}

enum class Command { invalid, quit, acquire, run, drop };
struct Request {
    Command command = Command::invalid;
    uint32_t slot = 0;
    uint64_t generation = 0;
    uint32_t new_tokens = 0;
    std::vector<int64_t> prompt;
};

template<class T> inline bool number(std::string_view s, T& value) {
    if (s.empty()) return false;
    const auto r = std::from_chars(s.data(), s.data() + s.size(), value);
    return r.ec == std::errc{} && r.ptr == s.data() + s.size();
}

inline bool parse(std::string_view line, uint32_t capacity, int64_t vocab, Request& out) {
    out = {};
    if (line == "QUIT") { out.command = Command::quit; return true; }
    if (!capacity || capacity > 262144 || vocab <= 0) return false;
    auto field = [&](std::string_view& value) {
        const auto pos = line.find(' ');
        if (pos == line.npos || pos == 0) return false;
        value = line.substr(0, pos);
        line.remove_prefix(pos + 1);
        return !line.empty();
    };
    std::string_view op, slot;
    if (!field(op)) return false;
    if (op == "NEW") {
        if (!number(line, out.slot) || out.slot >= 4) return false;
        out.command = Command::acquire;
        return true;
    }
    if (!field(slot) || !number(slot, out.slot) || out.slot >= 4) return false;
    if (op == "DROP") {
        if (!number(line, out.generation) || !out.generation) return false;
        out.command = Command::drop;
        return true;
    }
    if (op != "RUN") return false;
    std::string_view gen, count;
    if (!field(gen) || !number(gen, out.generation) || !out.generation ||
        !field(count) || !number(count, out.new_tokens) || out.new_tokens > capacity) return false;
    // Parse bounded tokens separately from total admission. A well-formed
    // request that would exceed the slot's capacity is a capacity refusal.
    const uint32_t limit = capacity;
    for (;;) {
        const auto pos = line.find(',');
        int64_t token = -1;
        if (out.prompt.size() >= limit || !number(line.substr(0, pos), token) || token < 0 || token >= vocab)
            return false;
        out.prompt.push_back(token);
        if (pos == line.npos) break;
        line.remove_prefix(pos + 1);
    }
    out.command = Command::run;
    return true;
}

// Consume the whole line but never retain more than limit bytes. An
// overlong frame is represented as an empty invalid request, not a prefix.
inline bool read_line(std::istream& in, std::string& line, size_t limit) {
    using Traits = std::char_traits<char>;
    auto* buf = in.rdbuf();
    line.clear();
    bool overflow = false;
    for (;;) {
        const auto c = buf->sbumpc();
        if (Traits::eq_int_type(c,Traits::eof())) return false; // no unterminated transaction
        if (Traits::to_char_type(c) == '\n') {
            if (overflow) line.clear();
            return true;
        }
        if (line.size() < limit) line += Traits::to_char_type(c);
        else overflow = true;
    }
}

inline bool extends(const std::vector<int64_t>& committed, const std::vector<int64_t>& prompt) {
    return committed.size() <= prompt.size() && std::equal(committed.begin(), committed.end(), prompt.begin());
}

} // namespace strata::program::orin_four_slot
