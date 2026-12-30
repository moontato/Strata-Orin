// Restricted, serial two-owner execution probe. No backend dependencies.
#pragma once
#include <algorithm>
#include <array>
#include <charconv>
#include <cstdint>
#include <string>
#include <string_view>
#include <vector>

namespace strata::program::orin_two_owner {

// Check the name and value, not truthiness: some backend hooks act on presence.
// The runner must additionally start with a clean environment (see the recipe).
//
// sampled_mtp_lane is the launch that asked for --orin-shared-mtp-batch.  Only that lane reads STRATA_MTP_WITNESS
// (orin_shared_mtp_cuda.hpp reads it once, at adapter construction, and prints nothing unless it is exactly "1"), so only
// that lane admits it, and only in the two values that lane understands: "1" states that the wave witness is wanted, "0"
// states that this launch will not print it.  The witness decides nothing and emits no token - it names, per wave, the
// draft the drafter proposed and the target row's own sample for the same position - so it is admitted as a measurement,
// not as a knob.  Every other STRATA_* or CUBLAS_* override stays refused, on this lane and on every other one, with the
// same words as before, and a witness value that is neither "1" nor "0" is refused rather than guessed at.
inline bool environment_entry_allowed(std::string_view entry, bool sampled_mtp_lane) {
    const auto eq = entry.find('=');
    if (eq == entry.npos) return false;
    const auto name = entry.substr(0, eq), value = entry.substr(eq + 1);
    if (name == "STRATA_MEM_ADMIT") return value == "strict";
    if (name == "STRATA_PREFILL_CPU_SHARE") return value == "0";
    if (name == "STRATA_MEM_RESERVE_GIB") return value == "8";
    if (name == "STRATA_MTP_WITNESS") return sampled_mtp_lane && (value == "1" || value == "0");
    if (name == "STRATA_SAMPLER_STREAM_CHAIN") return value == "1" || value == "0";
    if (name.substr(0, 7) == "STRATA_" || name.substr(0, 7) == "CUBLAS_") return false;
    if (name.substr(0, 5) == "CUDA_") return name == "CUDA_VISIBLE_DEVICES";
    return true;
}

// The serial shared-KV serving lane and the two-owner/four-slot probes keep the rule exactly as it was: they do not
// read the wave witness, so they do not admit it.
inline bool environment_entry_allowed(std::string_view entry) { return environment_entry_allowed(entry, false); }

// The CUDA driver gives no hard bound for streams, graph instantiation or
// lazy backend initialization. The four 256 MiB phase allowances form one
// conserved pool; a phase may use another phase's unused opaque budget.
inline constexpr uint64_t kBackendAllowance = 256ull << 20;
inline constexpr uint64_t kTotalBackendAllowance = 4 * kBackendAllowance;

struct BackendSpend {
    uint64_t remaining = kTotalBackendAllowance;

    // Never credit a rise in free memory, or carry unused explicit prices to
    // another phase. Charge the larger host/device excess, not their sum:
    // these are two observations of the same integrated memory pool.
    bool charge(uint64_t host_before, uint64_t host_after, uint64_t device_before,
                uint64_t device_after, uint64_t priced) {
        const auto drop = [](uint64_t before, uint64_t after) {
            return before > after ? before - after : uint64_t{0};
        };
        const uint64_t observed = std::max(drop(host_before, host_after), drop(device_before, device_after));
        const uint64_t excess = observed > priced ? observed - priced : 0;
        if (excess > remaining) return false;
        remaining -= excess;
        return true;
    }
};
inline bool has_room(uint64_t host, uint64_t device, uint64_t floor, uint64_t planned) {
    const auto room = std::min(host, device);
    return room >= floor && planned <= room - floor;
}
inline bool within_spend(uint64_t before, uint64_t after, uint64_t planned) {
    return after >= before || before - after <= planned;
}

struct Request {
    int owner = -1;
    int64_t new_tokens = 0;
    std::vector<int64_t> prompt;
};

inline bool integer(std::string_view s, int64_t& n) {
    if (s.empty()) return false;
    auto r = std::from_chars(s.data(), s.data() + s.size(), n);
    return r.ec == std::errc{} && r.ptr == s.data() + s.size() && n >= 0;
}

// OWN <0|1> <new tokens> <comma-separated full prompt>. A zero generation
// budget commits the entire prompt, allowing a full-capacity occupancy test.
inline bool parse(std::string_view line, int64_t capacity, int64_t vocab, Request& r) {
    r = {};
    if (line.substr(0, 4) != "OWN " || capacity <= 0 || capacity > 262144 || vocab <= 0) return false;
    line.remove_prefix(4);
    auto field = [&]() {
        auto k = line.find(' ');
        if (k == line.npos) { line = {}; return std::string_view{}; }
        auto s = line.substr(0, k);
        line.remove_prefix(k + 1);
        return s;
    };
    int64_t owner = -1;
    if (!integer(field(), owner) || owner > 1 || !integer(field(), r.new_tokens) ||
        r.new_tokens > capacity || line.empty()) return false;
    r.owner = (int) owner;
    const auto limit = capacity - r.new_tokens;
    for (;;) {
        auto k = line.find(',');
        int64_t t = 0;
        if ((int64_t) r.prompt.size() >= limit || !integer(line.substr(0, k), t) || t >= vocab) return false;
        r.prompt.push_back(t);
        if (k == line.npos) break;
        line.remove_prefix(k + 1);
    }
    return !r.prompt.empty();
}

struct History {
    std::vector<int64_t> committed;
    int32_t next = -1; // next target-model greedy pick, valid iff committed is nonempty
    bool poisoned = false;
};

struct Result {
    int64_t reused = 0, prompt = 0, generated = 0;
};

// The callbacks are synchronous. They are bound once to a persistent owner;
// no backend state is copied. A failure poisons the owner and the engine caller
// must exit (never use the other owner after a possibly asynchronous GPU fault).
// Emit only after the output token itself has been committed, so both owners may
// be independently filled to capacity with no pending tail token.
template<class Reset, class Prefill, class Step, class Emit>
bool execute(History& h, const Request& r, int64_t capacity, int64_t vocab,
             Reset reset, Prefill prefill, Step step, Emit emit, Result& result) {
    result = {};
    if (h.poisoned || r.prompt.empty() || r.new_tokens < 0 ||
        (int64_t) r.prompt.size() > capacity || r.new_tokens > capacity - (int64_t) r.prompt.size() ||
        std::any_of(r.prompt.begin(), r.prompt.end(), [&](int64_t t) { return t < 0 || t >= vocab; })) return false;
    const auto fail = [&]() { h.poisoned = true; return false; };
    const bool extends = !h.committed.empty() && h.committed.size() <= r.prompt.size() &&
        std::equal(h.committed.begin(), h.committed.end(), r.prompt.begin());
    if (!extends) {
        if (!reset()) return fail();
        h.committed.clear();
        h.next = -1;
    }
    result.reused = (int64_t) h.committed.size();
    result.prompt = (int64_t) r.prompt.size();
    const int64_t remaining = result.prompt - result.reused;
    if (remaining > 0) {
        if (remaining > 1 && !prefill(r.prompt.data() + result.reused, remaining - 1, result.reused)) return fail();
        if (!step((int32_t) r.prompt.back(), result.prompt - 1, h.next)) return fail();
        h.committed.assign(r.prompt.begin(), r.prompt.end());
    }
    for (int64_t i = 0; i < r.new_tokens; ++i) {
        const int32_t t = h.next;
        if (t < 0 || t >= vocab || !step(t, (int64_t) h.committed.size(), h.next)) return fail();
        h.committed.push_back(t);
        ++result.generated;
        emit(t);
    }
    return true;
}

} // namespace strata::program::orin_two_owner
