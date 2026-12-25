// Explicit host protocol for sampled-MTP batches on the Orin shared-KV serving lane.
// The serial S_RUN protocol is deliberately left unchanged; this protocol only schedules bounded, named owners.
#pragma once

#include "strata/core/sampled_mtp_batch.hpp"
#include "strata/kernels/sampler.hpp"
#include "strata/program/orin_shared_serve.hpp"

#include <array>
#include <charconv>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <istream>
#include <ostream>
#include <string>
#include <string_view>
#include <vector>

namespace strata::program::orin_shared_mtp_batch {

// Wire command: S_BATCH count followed by count space-separated clauses:
// slot:generation:max_new:seed:temperature:top_k:top_p:min_p:min_keep:penalty_last_n:penalty_repeat:penalty_freq:
// penalty_present:prompt_token_csv. Temperature zero is greedy. This first wire form has no logit-bias or Gumbel flag.
using Error = strata::program::orin_shared_serve::Error;
using Status = strata::program::orin_shared_serve::Status;

struct Request {
    uint32_t slot = 0;
    uint64_t generation = 0;
    uint32_t max_new = 0;
    uint32_t prompt_tokens = 0;
    strata::kernels::SamplerParams sampling{};
    // View into the bounded input line; the backend must consume/copy it during preflight_batch().
    std::string_view prompt_csv;
};

struct WaveOutput {
    uint32_t slot = 0;
    uint64_t generation = 0;
    std::vector<int32_t> tokens; // accepted output tokens emitted by this wave (one or two)
    uint32_t prompt_tokens = 0;
    uint32_t reused = 0;
    uint32_t produced = 0;       // cumulative generated tokens, including this wave
    uint32_t occupied = 0;       // prompt_tokens + produced committed input cells
    bool done = false;           // max_new reached or a configured terminal token was emitted
};

// Convert one owner-local accepted-prefix result to the pump's output/cell contract. Rejected row-0 target samples
// stay pending in `result.next`; they are emitted and counted only after a later wave consumes them.
inline bool to_wave_output(const strata::core::sampled_mtp::Result& result, uint32_t prompt_tokens,
                           uint32_t reused, uint32_t previous_produced, int64_t vocab, WaveOutput& out) {
    if (result.slot >= 4 || result.generation == 0 || result.emitted_count == 0 || result.emitted_count > 2 ||
        result.accepted_rows != result.emitted_count || result.accepted_draft != (result.emitted_count == 2) ||
        result.next < 0 || vocab <= 0 || result.next >= vocab || reused > prompt_tokens ||
        previous_produced > UINT32_MAX - result.emitted_count) return false;
    const uint32_t produced = previous_produced + result.emitted_count;
    const uint64_t occupied = (uint64_t) prompt_tokens + produced;
    if (occupied > UINT32_MAX || result.committed_cells < 0 ||
        (uint64_t) result.committed_cells != occupied) return false;
    for (uint32_t i = 0; i < result.emitted_count; ++i)
        if (result.emitted[i] < 0 || result.emitted[i] >= vocab) return false;
    out.slot = result.slot;
    out.generation = result.generation;
    out.tokens.assign(result.emitted.begin(), result.emitted.begin() + result.emitted_count);
    out.prompt_tokens = prompt_tokens;
    out.reused = reused;
    out.produced = produced;
    out.occupied = (uint32_t) occupied;
    out.done = result.done;
    return true;
}

// One float rule for both lanes: the serial S_CFG frame and this clause read the same numbers the same way
// (orin_shared_serve.hpp; it was this file's local helper until the serial lane needed it too).
using strata::program::orin_shared_serve::parse_float;

inline bool take_word(std::string_view& rest, std::string_view& word) {
    if (rest.empty() || rest.front() == ' ') return false;
    const size_t at = rest.find(' ');
    if (at == 0) return false;
    if (at == std::string_view::npos) {
        word = rest;
        rest = {};
        return !word.empty();
    }
    word = rest.substr(0, at);
    rest.remove_prefix(at + 1);
    return !word.empty() && !rest.empty() && rest.front() != ' ';
}

inline bool prompt_count(std::string_view csv, uint32_t& count) {
    count = 0;
    if (csv.empty()) return false;
    for (;;) {
        const size_t comma = csv.find(',');
        int64_t token = -1;
        if (!strata::program::orin_four_slot::number(csv.substr(0, comma), token) || token < 0 || token > INT32_MAX ||
            count == UINT32_MAX) return false;
        ++count;
        if (comma == std::string_view::npos) return true;
        csv.remove_prefix(comma + 1);
        if (csv.empty()) return false;
    }
}

inline bool parse_request_clause(std::string_view text, Request& out) {
    std::array<std::string_view, 14> f{};
    for (size_t i = 0; i + 1 < f.size(); ++i) {
        const size_t at = text.find(':');
        if (at == std::string_view::npos || at == 0) return false;
        f[i] = text.substr(0, at);
        text.remove_prefix(at + 1);
    }
    f.back() = text;
    if (f.back().empty() || f.back().find(':') != std::string_view::npos) return false;

    uint32_t top_k = 0, min_keep = 0, penalty_last_n = 0;
    float temperature = 0.0f, top_p = 0.0f, min_p = 0.0f;
    float penalty_repeat = 0.0f, penalty_freq = 0.0f, penalty_present = 0.0f;
    if (!strata::program::orin_four_slot::number(f[0], out.slot) || out.slot >= 4 ||
        !strata::program::orin_four_slot::number(f[1], out.generation) || !out.generation ||
        !strata::program::orin_four_slot::number(f[2], out.max_new) || !out.max_new ||
        !strata::program::orin_four_slot::number(f[3], out.sampling.seed) ||
        !parse_float(f[4], temperature) || temperature < 0.0f || temperature > 100.0f ||
        !strata::program::orin_four_slot::number(f[5], top_k) || top_k > 64 ||
        !parse_float(f[6], top_p) || top_p < 0.0f || top_p > 1.0f ||
        !parse_float(f[7], min_p) || min_p < 0.0f || min_p > 1.0f ||
        !strata::program::orin_four_slot::number(f[8], min_keep) || min_keep == 0 || min_keep > 64 ||
        !strata::program::orin_four_slot::number(f[9], penalty_last_n) || penalty_last_n > 4096 ||
        !parse_float(f[10], penalty_repeat) || penalty_repeat < 0.01f || penalty_repeat > 100.0f ||
        !parse_float(f[11], penalty_freq) || penalty_freq < -100.0f || penalty_freq > 100.0f ||
        !parse_float(f[12], penalty_present) || penalty_present < -100.0f || penalty_present > 100.0f ||
        !prompt_count(f[13], out.prompt_tokens)) return false;
    out.sampling.temperature = temperature;
    out.sampling.top_k = (int) top_k;
    out.sampling.top_p = top_p;
    out.sampling.min_p = min_p;
    out.sampling.min_keep = (int) min_keep;
    out.sampling.penalty_last_n = (int) penalty_last_n;
    out.sampling.penalty_repeat = penalty_repeat;
    out.sampling.penalty_freq = penalty_freq;
    out.sampling.penalty_present = penalty_present;
    out.sampling.greedy = temperature == 0.0f;
    out.sampling.logit_bias = nullptr;
    out.prompt_csv = f[13];
    return true;
}

inline bool parse_batch(std::string_view line, std::vector<Request>& out) {
    out.clear();
    std::string_view op, count_text;
    if (!take_word(line, op) || op != "S_BATCH" || !take_word(line, count_text)) return false;
    uint32_t count = 0;
    if (!strata::program::orin_four_slot::number(count_text, count) || count == 0 || count > 4) return false;
    out.reserve(count);
    std::array<bool, 4> seen{};
    for (uint32_t i = 0; i < count; ++i) {
        std::string_view clause;
        Request request;
        if (!take_word(line, clause) || !parse_request_clause(clause, request) || seen[request.slot]) {
            out.clear();
            return false;
        }
        seen[request.slot] = true;
        out.push_back(request);
    }
    return line.empty();
}

inline bool valid_error(Error e) {
    return strata::program::orin_shared_serve::valid_error(e);
}
inline const char* error_name(Error e) {
    return strata::program::orin_shared_serve::error_name(e);
}
inline bool write_line(std::ostream& output, const std::string& line) {
    return strata::program::orin_shared_serve::write_line(output, line);
}

// Backend contract:
//   create(slot, generation_out), drop(slot, generation), attach_images(slot, generation, count, clause, error_out,
//   reply_out),
//   preflight_batch(requests, capacity, vocab, error_out, reused_by_slot),
//   prefill_batch_unit(all_prompts_ready_out), decode_batch_wave(outputs),
//   finish_run(slot, generation, occupied), cancel_generation(slot, generation),
//   finish_batch(), shutdown_fence().
// preflight_batch validates every member and page budget atomically, then copies every prompt/sampler value it needs.
// attach_images records the pictures one lease names, with the clause already checked by the parser, and is only
// accepted while no batch is active.  A member with no attached picture has no plan and stays in the text-only lane.
// prefill_batch_unit performs one bounded all-owner unit and fences before returning. decode_batch_wave returns only
// verified committed tokens; it may return one or two per active owner. Cancellation is generation-scoped and fences
// that owner's in-flight MTP work before releasing its lease. shutdown_fence() drains all remaining work before quit/EOF
// can return to teardown. The backend retains the shared pool's global transaction serialization and fail-stop rules;
// this pump does not make GPU calls concurrent.
// A refused transaction names the boundary that stopped the lane.  Every Status::fatal below carries one, so a run
// reports which invariant refused instead of one generic line; the caller prints it beside the backend's own words.
struct Refusal {
    const char* boundary = nullptr;
};

template<class Backend>
Status pump(std::istream& input, std::ostream& output, Backend& backend, uint32_t capacity, int64_t vocab,
           size_t line_limit, Refusal* refusal = nullptr) {
    auto refuse = [&](const char* boundary) {
        if (refusal) refusal->boundary = boundary;
        return Status::fatal;
    };
    if (!capacity || capacity > 262144 || vocab <= 0 || line_limit == 0)
        return refuse("pump: handshake capacity, vocabulary or line bound");
    // The same handshake the serial lane sends, with the protocol number this lane's owner uses: the geometry is the
    // ledger's, not a copy of it.
    const std::string ready = "S_READY 2 " + std::to_string(core::OrinSharedKvPool::slot_count) + " " +
                              std::to_string(core::OrinSharedKvPool::physical_cells) + " " +
                              std::to_string(core::OrinSharedKvPool::conversation_cells);
    if (!write_line(output, ready)) return refuse("pump: ready frame write");
    std::string line;
    bool active = false, prefilling = false;
    std::array<bool, 4> live{};
    std::array<uint64_t, 4> generations{};
    std::array<uint32_t, 4> prompt_counts{}, limits{}, reused{}, produced{};
    for (;;) {
        if (!strata::program::orin_four_slot::read_line(input, line, line_limit)) {
            const bool partial_frame = !line.empty();
            if (!backend.shutdown_fence()) return refuse("pump: shutdown fence after the wire ended");
            return partial_frame ? refuse("pump: unterminated control frame") : Status::idle_eof;
        }
        if (line.empty()) {
            if (active) return refuse("pump: empty control line during a batch");
            if (!write_line(output, "S_ERR invalid_request")) return refuse("pump: empty frame rejection write");
            continue;
        }
        if (!active) {
            if (line == "S_QUIT") {
                if (!backend.shutdown_fence() || !write_line(output, "S_BYE")) return refuse("pump: quit fence or bye frame");
                return Status::quit;
            }
            const auto space = line.find(' ');
            const std::string_view op = std::string_view(line).substr(0, space);
            if (op == "S_BATCH") {
                std::vector<Request> requests;
                if (!parse_batch(line, requests)) {
                    if (!write_line(output, "S_ERR invalid_request")) return refuse("pump: invalid batch rejection write");
                    continue;
                }
                bool capacity_ok = true;
                for (const auto& r : requests)
                    capacity_ok = capacity_ok && r.prompt_tokens <= capacity && r.max_new <= capacity - r.prompt_tokens;
                if (!capacity_ok) {
                    if (!write_line(output, "S_ERR capacity")) return refuse("pump: capacity rejection write");
                    continue;
                }
                std::array<uint32_t, 4> reused_by_slot{};
                Error error = Error::invalid_request;
                if (!backend.preflight_batch(requests, capacity, vocab, error, reused_by_slot)) {
                    if (!strata::program::orin_shared_serve::valid_error(error) ||
                        !write_line(output, std::string("S_ERR ") + strata::program::orin_shared_serve::error_name(error)))
                        return refuse("pump: batch preflight error name or write");
                    continue;
                }
                active = true;
                prefilling = true;
                live.fill(false);
                generations.fill(0);
                prompt_counts.fill(0);
                limits.fill(0);
                reused.fill(0);
                produced.fill(0);
                std::string accepted = "S_ACCEPT_BATCH " + std::to_string(requests.size());
                for (const auto& r : requests) {
                    if (reused_by_slot[r.slot] > r.prompt_tokens)
                        return refuse("pump: accepted reused cells exceed the accepted prompt");
                    live[r.slot] = true;
                    generations[r.slot] = r.generation;
                    prompt_counts[r.slot] = r.prompt_tokens;
                    limits[r.slot] = r.max_new;
                    reused[r.slot] = reused_by_slot[r.slot];
                    accepted += " " + std::to_string(r.slot) + ":" + std::to_string(r.generation) + ":" +
                                std::to_string(r.prompt_tokens) + ":" + std::to_string(reused[r.slot]);
                }
                if (!write_line(output, accepted) || !write_line(output, "S_POLL_BATCH"))
                    return refuse("pump: batch acceptance frame write");
                continue;
            }
            strata::program::orin_shared_serve::Request request;
            if (!strata::program::orin_shared_serve::parse_request(line, request)) {
                if (!write_line(output, "S_ERR invalid_request")) return refuse("pump: invalid request rejection write");
                continue;
            }
            if (request.kind == strata::program::orin_shared_serve::Request::Kind::create) {
                uint64_t generation = 0;
                if (!backend.create(request.slot, generation) || generation == 0 ||
                    !write_line(output, "S_NEW " + std::to_string(request.slot) + " " + std::to_string(generation)))
                    return refuse("pump: owner create refusal or new frame write");
                continue;
            }
            if (request.kind == strata::program::orin_shared_serve::Request::Kind::drop) {
                if (!backend.drop(request.slot, request.generation) ||
                    !write_line(output, "S_DROP " + std::to_string(request.slot) + " " + std::to_string(request.generation)))
                    return refuse("pump: owner drop refusal or drop frame write");
                continue;
            }
            if (request.kind == strata::program::orin_shared_serve::Request::Kind::images) {
                if constexpr (!strata::program::orin_shared_serve::takes_pictures_v<Backend>) {
                    if (!write_line(output, "S_ERR invalid_request")) return refuse("pump: picture frame on a lane with no picture support");
                    continue;
                } else {
                    std::string reply;
                    Error error = Error::invalid_request;
                    if (!backend.attach_images(request.slot, request.generation, request.image_count, request.image_clause,
                                               error, reply) || reply.empty()) {
                        if (!strata::program::orin_shared_serve::valid_error(error) ||
                            !write_line(output, std::string("S_ERR ") + strata::program::orin_shared_serve::error_name(error)))
                            return refuse("pump: picture attach error name or write");
                        continue;
                    }
                    if (!write_line(output, reply)) return refuse("pump: picture attach frame write");
                    continue;
                }
            }
            if (!write_line(output, "S_ERR invalid_request")) return refuse("pump: unsupported request rejection write");
            continue;
        }

        if (line == "S_QUIT") {
            if (!backend.shutdown_fence() || !write_line(output, "S_BYE")) return refuse("pump: quit fence or bye frame during a batch");
            return Status::quit;
        }
        if (line.rfind("S_CANCEL ", 0) == 0) {
            std::string_view cancel(line);
            std::string_view op, slot_text, generation_text;
            uint32_t slot = 0;
            uint64_t generation = 0;
            if (!take_word(cancel, op) || op != "S_CANCEL" || !take_word(cancel, slot_text) ||
                !take_word(cancel, generation_text) || !cancel.empty() ||
                !strata::program::orin_four_slot::number(slot_text, slot) || slot >= live.size() ||
                !strata::program::orin_four_slot::number(generation_text, generation) || !live[slot] ||
                generations[slot] != generation || !backend.cancel_generation(slot, generation) ||
                !write_line(output, "S_CANCELLED " + std::to_string(slot) + " " + std::to_string(generation)))
                return refuse("pump: cancellation frame, owner lease, or generation fence");
            live[slot] = false;
        } else if (line != "S_NEXT_BATCH") {
            return refuse("pump: control frame outside the batch protocol");
        } else if (prefilling) {
            bool ready = false;
            if (!backend.prefill_batch_unit(ready)) return refuse("pump: prefill unit refusal");
            if (ready) {
                prefilling = false;
                if (!write_line(output, "S_PREFILLED_BATCH")) return refuse("pump: prefill completion frame write");
            }
        } else {
            std::vector<WaveOutput> wave;
            if (!backend.decode_batch_wave(wave)) return refuse("pump: decode wave refusal");
            std::array<const WaveOutput*, 4> by_slot{};
            for (const auto& item : wave) {
                const uint32_t slot = item.slot;
                if (slot >= live.size()) return refuse("pump: wave names a slot outside the owner set");
                if (!live[slot]) return refuse("pump: wave names an owner that is not live");
                if (by_slot[slot] != nullptr) return refuse("pump: wave names one owner twice");
                if (generations[slot] != item.generation) return refuse("pump: wave generation differs from the accepted lease");
                if (item.prompt_tokens != prompt_counts[slot]) return refuse("pump: wave prompt length differs from the accepted prompt");
                if (item.reused != reused[slot]) return refuse("pump: wave reused cells differ from the accepted reuse");
                if (item.tokens.empty()) return refuse("pump: wave emits no token for an active owner");
                if (item.tokens.size() > 2) return refuse("pump: wave emits more than two tokens for one owner");
                if (produced[slot] > limits[slot]) return refuse("pump: owner already exceeds its output limit");
                if (item.tokens.size() > limits[slot] - produced[slot]) return refuse("pump: wave exceeds the owner's output limit");
                if (item.produced != produced[slot] + item.tokens.size()) return refuse("pump: wave produced count is inconsistent");
                if (!item.done && item.produced == limits[slot]) return refuse("pump: owner reached its limit without done");
                if (item.occupied != prompt_counts[slot] + item.produced) return refuse("pump: wave occupancy is inconsistent");
                if (item.occupied > capacity) return refuse("pump: wave occupancy exceeds the owner capacity");
                for (int32_t token : item.tokens)
                    if (token < 0 || token >= vocab) return refuse("pump: wave token outside the vocabulary");
                by_slot[slot] = &item;
            }
            for (size_t slot = 0; slot < live.size(); ++slot) {
                if (live[slot] && by_slot[slot] == nullptr) return refuse("pump: active owner missing from its wave");
                if (by_slot[slot] != nullptr && by_slot[slot]->done &&
                    !backend.finish_run((uint32_t) slot, generations[slot], by_slot[slot]->occupied))
                    return refuse("pump: owner completion refusal");
            }
            for (const auto& item : wave) {
                const uint32_t slot = item.slot;
                for (int32_t token : item.tokens)
                    if (!write_line(output, "S_T " + std::to_string(slot) + " " + std::to_string(item.generation) + " " +
                                        std::to_string(token))) return refuse("pump: token frame write");
                produced[slot] = item.produced;
                if (item.done) {
                    if (!write_line(output, "S_DONE " + std::to_string(slot) + " " + std::to_string(item.generation) + " " +
                                            std::to_string(item.prompt_tokens) + " " + std::to_string(item.reused) + " " +
                                            std::to_string(item.produced) + " " + std::to_string(item.occupied)))
                        return refuse("pump: done frame write");
                    live[slot] = false;
                }
            }
        }
        bool any_live = false;
        for (bool is_live : live) any_live = any_live || is_live;
        if (!any_live) {
            if (!backend.finish_batch()) return refuse("pump: batch completion refusal");
            active = false;
            prefilling = false;
        } else if (!write_line(output, "S_POLL_BATCH")) {
            return refuse("pump: batch poll frame write");
        }
    }
}

} // namespace strata::program::orin_shared_mtp_batch
