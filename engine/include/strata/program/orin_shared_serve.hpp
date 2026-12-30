// Host-only serialized protocol core for the shared Orin serving adapter.
#pragma once

#include "strata/core/orin_shared_kv_pool.hpp"   // the handshake names the same geometry the backend's ledger is built from
#include "strata/program/orin_four_slot_probe.hpp"
#include "strata/program/orin_shared_vision.hpp"
#include "strata/kernels/sampler.hpp"

#include <charconv>
#include <cctype>
#include <cmath>
#include <cstdint>
#include <istream>
#include <ostream>
#include <string>
#include <string_view>
#include <type_traits>

namespace strata::program::orin_shared_serve {
namespace vision = strata::program::orin_shared_vision;

enum class Status { quit, idle_eof, fatal };
enum class Error { stale, prefix, capacity, invalid_request };
struct Request {
    enum class Kind { invalid, quit, create, drop, images, sampling, logit_bias, logprobs, run } kind = Kind::invalid;
    uint32_t slot = 0;
    uint64_t generation = 0;
    uint32_t max_new = 0;
    uint32_t prompt_tokens = 0;
    // Views the parser's bounded line; valid only until the next line is read.
    std::string_view prompt_csv;
    // S_IMG: the pictures this lease names for its next run.  The clause is checked here, before any backend
    // sees it, so an adapter never has to trust a grid or an id that the protocol already refuses.
    uint32_t image_count = 0;
    std::string_view image_clause;
    // S_CFG: the sampling this lease's next run draws with, in the sampled-MTP clause's field order (minus max_new,
    // see orin_shared_mtp_batch.hpp) so one set of ranges covers both lanes.  A run that receives no S_CFG is
    // configured exactly as it was before this frame existed: greedy, the launch profile's --temperature 0.
    strata::kernels::SamplerParams sampling;
    std::string_view bias_clause;
    int logprobs_top_k = -1;
};

// A number on this protocol that is not an integer: fully consumed, no trailing text, and finite - nan and inf are
// refused rather than reaching a sampler.  Shared with the sampled-MTP clause, which had this rule locally.
inline bool parse_float(std::string_view text, float& value) {
    if (text.empty()) return false;
    const auto parsed = std::from_chars(text.data(), text.data() + text.size(), value,
                                        std::chars_format::general);
    return parsed.ec == std::errc{} && parsed.ptr == text.data() + text.size() && std::isfinite(value);
}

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
    if (op == "S_IMG") {
        if (!field(count) || !orin_four_slot::number(count, out.image_count) ||
            out.image_count > vision::kMaxImagesPerOwner) return false;
        if (!out.image_count) {
            // Count zero: this lease names no picture for its next run, and anything it held before is dropped.
            if (!line.empty()) return false;
            out.kind = Request::Kind::images;
            return true;
        }
        std::vector<vision::ImageSource> sources;
        if (!vision::parse_image_clause(line, sources) || sources.size() != out.image_count) return false;
        out.image_clause = line;
        out.kind = Request::Kind::images;
        return true;
    }
    if (op == "S_LP") {
        uint32_t top_k = 0;
        std::string_view value;
        if (!field(value) || !line.empty() || !orin_four_slot::number(value, top_k) || top_k > 20) return false;
        out.logprobs_top_k = static_cast<int>(top_k);
        out.kind = Request::Kind::logprobs;
        return true;
    }
    if (op == "S_BIAS") {
        if (line.empty()) return false;
        for (unsigned char c : line) if (std::isspace(c) || c == 0) return false;
        // Check the entry shape here; the backend validates values and vocabulary.
        auto rest = line;
        while (!rest.empty()) {
            auto comma = rest.find(',');
            auto entry = rest.substr(0, comma);
            auto colon = entry.find(':');
            uint32_t id = 0;
            float value = 0;
            if (colon == entry.npos || !orin_four_slot::number(entry.substr(0, colon), id) ||
                !parse_float(entry.substr(colon + 1), value)) return false;
            if (comma == rest.npos) break;
            rest.remove_prefix(comma + 1);
            if (rest.empty()) return false;
        }
        out.bias_clause = line;
        out.kind = Request::Kind::logit_bias;
        return true;
    }
    // S_CFG: the sampling of this lease's next run.  Ten numbers, the sampled-MTP clause's order and ranges
    // (orin_shared_mtp_batch.hpp), checked here so no adapter has to trust a temperature or a penalty window that
    // the protocol already refuses.
    if (op == "S_CFG") {
        std::string_view seed, temperature, top_k, top_p, min_p, min_keep, last_n, repeat, freq, present;
        float t = 0.0f, tp = 0.0f, mp = 0.0f, pr = 0.0f, pf = 0.0f, pp = 0.0f;
        uint32_t uk = 0, mk = 0, pn = 0;
        if (!field(seed) || !field(temperature) || !field(top_k) || !field(top_p) || !field(min_p) ||
            !field(min_keep) || !field(last_n) || !field(repeat) || !field(freq) || !field(present) ||
            !line.empty() ||
            !orin_four_slot::number(seed, out.sampling.seed) ||
            !parse_float(temperature, t) || t < 0.0f || t > 100.0f ||
            !orin_four_slot::number(top_k, uk) || uk > 64 ||
            !parse_float(top_p, tp) || tp < 0.0f || tp > 1.0f ||
            !parse_float(min_p, mp) || mp < 0.0f || mp > 1.0f ||
            !orin_four_slot::number(min_keep, mk) || mk == 0 || mk > 64 ||
            !orin_four_slot::number(last_n, pn) || pn > 4096 ||
            !parse_float(repeat, pr) || pr < 0.01f || pr > 100.0f ||
            !parse_float(freq, pf) || pf < -100.0f || pf > 100.0f ||
            !parse_float(present, pp) || pp < -100.0f || pp > 100.0f) return false;
        out.sampling.temperature = t;
        out.sampling.top_k = (int) uk;
        out.sampling.top_p = tp;
        out.sampling.min_p = mp;
        out.sampling.min_keep = (int) mk;
        out.sampling.penalty_last_n = (int) pn;
        out.sampling.penalty_repeat = pr;
        out.sampling.penalty_freq = pf;
        out.sampling.penalty_present = pp;
        out.sampling.greedy = t == 0.0f;   // temperature <= 0 is the argmax path (strata/kernels/sampler.hpp)
        out.kind = Request::Kind::sampling;
        return true;
    }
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

// A backend that predates pictures has no attach_images; the pumps then refuse the frame instead of failing to
// compile.  A backend that has it is called with the clause exactly as the parser checked it.
template<class Backend, class = void> struct takes_pictures : std::false_type {};
template<class Backend>
struct takes_pictures<Backend, std::void_t<decltype(std::declval<Backend&>().attach_images(
    std::declval<uint32_t&>(), std::declval<uint64_t&>(), std::declval<uint32_t&>(), std::declval<std::string_view>(),
    std::declval<Error&>(), std::declval<std::string&>()))>> : std::true_type {};

template<class Backend>
inline constexpr bool takes_pictures_v = takes_pictures<Backend>::value;

// The same rule for sampling: a backend built before this frame existed refuses it (S_ERR invalid_request) instead
// of failing to compile; one that has apply_sampling is called with the parameters exactly as they were parsed.
template<class Backend, class = void> struct takes_sampling : std::false_type {};
template<class Backend>
struct takes_sampling<Backend, std::void_t<decltype(std::declval<Backend&>().apply_sampling(
    std::declval<uint32_t&>(), std::declval<uint64_t&>(), std::declval<const strata::kernels::SamplerParams&>(),
    std::declval<Error&>(), std::declval<std::string&>()))>> : std::true_type {};

template<class Backend>
inline constexpr bool takes_sampling_v = takes_sampling<Backend>::value;

template<class Backend, class = void> struct takes_logit_bias : std::false_type {};
template<class Backend>
struct takes_logit_bias<Backend, std::void_t<decltype(std::declval<Backend&>().apply_logit_bias(
    std::declval<uint32_t>(), std::declval<uint64_t>(), std::declval<std::string_view>(),
    std::declval<int64_t>(), std::declval<Error&>(), std::declval<std::string&>()))>> : std::true_type {};
template<class Backend>
inline constexpr bool takes_logit_bias_v = takes_logit_bias<Backend>::value;

template<class Backend, class = void> struct takes_logprobs : std::false_type {};
template<class Backend>
struct takes_logprobs<Backend, std::void_t<decltype(std::declval<Backend&>().apply_logprobs(
    std::declval<uint32_t>(), std::declval<uint64_t>(), std::declval<int>(),
    std::declval<Error&>(), std::declval<std::string&>())),
    decltype(std::declval<Backend&>().token_logprob(std::declval<uint32_t>(),
    std::declval<uint64_t>(), std::declval<std::string&>()))>> : std::true_type {};
template<class Backend>
inline constexpr bool takes_logprobs_v = takes_logprobs<Backend>::value;

template<class Backend, class = void> struct takes_draft_stats : std::false_type {};
template<class Backend>
struct takes_draft_stats<Backend, std::void_t<decltype(std::declval<Backend&>().draft_stats(
    std::declval<uint64_t&>(), std::declval<uint64_t&>()))>> : std::true_type {};
template<class Backend>
inline constexpr bool takes_draft_stats_v = takes_draft_stats<Backend>::value;

// Preserve the score of the candidate about to be emitted while decode computes the following candidate.
inline void handoff_token_logprob(std::string& next, std::string& emitted) { emitted.swap(next); }

// What a lease draws with when no frame named a sampling: the greedy pick this lane pins at startup.  SamplerParams'
// own defaults are a sampled configuration (top_k 20, top_p 0.95, temperature 1), so the greedy state has to be
// spelled out; these are the values the sampled-MTP lane's own greedy control row draws with, and the values the
// Python side's sampling defaults name.
inline strata::kernels::SamplerParams greedy_serving_sampling() {
    strata::kernels::SamplerParams p;
    p.top_k = 0;              // 0: no shortlist is built at all on the argmax path
    p.top_p = 1.0f;           // 1.0 disables the filter
    p.min_p = 0.0f;           // 0 disables
    p.min_keep = 1;
    p.temperature = 0.0f;     // <= 0 is the argmax path
    p.penalty_last_n = 0;     // 0 disables the penalties
    p.penalty_repeat = 1.0f;
    p.penalty_freq = 0.0f;
    p.penalty_present = 0.0f;
    p.seed = 0;
    p.counter = 0;
    p.greedy = true;
    p.logit_bias = nullptr;
    p.gumbel = false;
    return p;
}

inline bool serving_sampling_alters_draw(const strata::kernels::SamplerParams& p) {
    const bool has_penalty = p.penalty_last_n > 0 &&
        (p.penalty_repeat != 1.0f || p.penalty_freq != 0.0f || p.penalty_present != 0.0f);
    return !p.greedy || p.temperature > 0.0f || has_penalty;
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
// Pictures arrive before the run that uses them: attach_images(slot, gen, count, clause, error_out, reply_out)
// records the pictures this lease names, with the clause already checked by the parser.  The run's preflight is
// what matches them against the prompt's <|image_pad|> cells.  A lease with no attached picture has no plan, and
// every frame of such a run stays in the text-only lane.
// Sampling arrives the same way: apply_sampling(slot, gen, params, error_out, reply_out) names the parameters this
// lease's next run draws with, and the reply names the lease it configured (S_CFG <slot> <generation>).  A lease
// that never received one runs greedy.  The frame belongs to one run: the backend installs it for that lease when
// the run is admitted, and the lease is greedy again for the run after it.
template<class Backend>
Status pump(std::istream& input, std::ostream& output, Backend& backend,
           uint32_t capacity, int64_t vocab, size_t line_limit) {
    // S_READY <protocol> <owners> <physical cells> <cells per owner>, read straight off the ledger the backend hands
    // out: a client sizes its own request bounds from these and the Python side compares them field for field.
    const std::string ready = "S_READY 1 " + std::to_string(core::OrinSharedKvPool::slot_count) + " " +
                              std::to_string(core::OrinSharedKvPool::physical_cells) + " " +
                              std::to_string(core::OrinSharedKvPool::conversation_cells);
    if (!write_line(output, ready)) return Status::fatal;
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
        if (request.kind == Request::Kind::images) {
            if constexpr (!takes_pictures_v<Backend>) {
                // This backend was built before pictures existed on this lane: the frame is refused, and the text-only
                // protocol it does answer is untouched.
                if (!write_line(output, "S_ERR invalid_request")) return Status::fatal;
                continue;
            } else {
                std::string reply;
                Error error = Error::invalid_request;
                if (!backend.attach_images(request.slot, request.generation, request.image_count, request.image_clause,
                                           error, reply)) {
                    if (!valid_error(error) || !write_line(output, std::string("S_ERR ") + error_name(error))) return Status::fatal;
                    continue;
                }
                if (!write_line(output, reply)) return Status::fatal;
                continue;
            }
        }

        if (request.kind == Request::Kind::sampling) {
            if constexpr (!takes_sampling_v<Backend>) {
                // This backend has no sampling path: the frame is refused by name, and the greedy protocol it does
                // answer is untouched.
                if (!write_line(output, "S_ERR invalid_request")) return Status::fatal;
                continue;
            } else {
                std::string reply;
                Error error = Error::invalid_request;
                if (!backend.apply_sampling(request.slot, request.generation, request.sampling, error, reply)) {
                    if (!valid_error(error) || !write_line(output, std::string("S_ERR ") + error_name(error))) return Status::fatal;
                    continue;
                }
                if (!write_line(output, reply)) return Status::fatal;
                continue;
            }
        }

        if (request.kind == Request::Kind::logprobs) {
            if constexpr (!takes_logprobs_v<Backend>) {
                if (!write_line(output, "S_ERR invalid_request")) return Status::fatal;
            } else {
                std::string reply;
                Error error = Error::invalid_request;
                if (!backend.apply_logprobs(request.slot, request.generation, request.logprobs_top_k, error, reply)) {
                    if (!valid_error(error) || !write_line(output, std::string("S_ERR ") + error_name(error))) return Status::fatal;
                } else if (!write_line(output, reply)) return Status::fatal;
            }
            continue;
        }
        if (request.kind == Request::Kind::logit_bias) {
            if constexpr (!takes_logit_bias_v<Backend>) {
                if (!write_line(output, "S_ERR invalid_request")) return Status::fatal;
            } else {
                std::string reply;
                Error error = Error::invalid_request;
                if (!backend.apply_logit_bias(request.slot, request.generation, request.bias_clause, vocab, error, reply)) {
                    if (!valid_error(error) || !write_line(output, std::string("S_ERR ") + error_name(error))) return Status::fatal;
                } else if (!write_line(output, reply)) return Status::fatal;
            }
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
        std::string lp_clause;
        bool terminal = false;
        bool decode_cancelled = false;
        while (produced < request.max_new) {
            int64_t token = 0;
            if (!backend.decode(request.slot, request.generation, token) || token < 0 || token >= vocab ||
                !write_line(output, "S_T " + std::to_string(request.slot) + " " + std::to_string(request.generation) + " " + std::to_string(token))) return Status::fatal;
            ++produced;
            if constexpr (takes_logprobs_v<Backend>) {
                if (backend.token_logprob(request.slot, request.generation, lp_clause) &&
                    !write_line(output, "S_LP " + std::to_string(request.slot) + " " +
                               std::to_string(request.generation) + " " + lp_clause)) return Status::fatal;
            }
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
        if (!terminal || !backend.finish_run(request.slot, request.generation, occupied)) return Status::fatal;
        std::string done = "S_DONE " + std::to_string(request.slot) + " " + std::to_string(request.generation) + " " +
                           std::to_string(request.prompt_tokens) + " " + std::to_string(reused) + " " +
                           std::to_string(produced) + " " + std::to_string(occupied);
        if constexpr (takes_draft_stats_v<Backend>) {
            uint64_t proposed = 0, accepted = 0;
            if (backend.draft_stats(proposed, accepted)) {
                if (accepted > proposed || accepted >= produced || proposed > uint64_t(produced) * 3) return Status::fatal;
                done += " " + std::to_string(proposed) + " " + std::to_string(accepted);
            }
        }
        if (!write_line(output, done)) return Status::fatal;
    }
}

} // namespace strata::program::orin_shared_serve
