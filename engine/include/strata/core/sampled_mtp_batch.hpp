// Host contract for one parallel sampled-MTP verification wave. CUDA execution and page ownership live in the
// serving adapter; this header pins row ordering, coupled Philox positions, accepted-prefix, and output semantics.
#pragma once

#include <algorithm>
#include <array>
#include <cstddef>
#include <cstdint>
#include <limits>
#include <vector>

namespace strata::core::sampled_mtp {

struct OwnerInput {
    uint32_t slot = 0;
    uint64_t generation = 0;
    int64_t position = 0;        // absolute cell of `current`, the first input row
    int32_t current = -1;        // token to consume and emit
    int32_t draft = -1;          // proposed token for the second input row
    uint32_t remaining = 0;      // output tokens still allowed, including `current`
    uint64_t seed = 0;           // owner-local Philox seed
    bool has_draft = false;
};

struct Row {
    uint32_t slot = 0;
    uint64_t generation = 0;
    uint32_t local = 0;
    int64_t position = 0;
    uint64_t philox_counter = 0; // target sample after this input row
    int32_t token = -1;
};

struct Group {
    uint32_t slot = 0;
    uint64_t generation = 0;
    size_t first = 0;
    uint32_t count = 0;          // one target row, or current + draft
    int64_t position = 0;
    uint64_t seed = 0;
    uint64_t coupled_counter = 0; // the draft for this wave must share row 0's target draw
    int32_t current = -1;
    int32_t draft = -1;
    uint32_t remaining = 0;
};

// Prompt-tail rows deliberately run through the qualified one-owner verifier shape. A caller may still batch the
// decode wave below; this keeps owner prompt initialization independent of how many other owners joined the request.
struct PromptTailRow {
    uint32_t slot = 0;
    int32_t token = -1;
    int64_t position = -1;
};

template<class RunOne>
inline bool run_prompt_tail_rows_serial(const PromptTailRow* rows, size_t count, RunOne&& run_one) {
    if (count && rows == nullptr) return false;
    for (size_t i = 0; i < count; ++i)
        if (!run_one(rows[i])) return false;
    return true;
}

struct Plan {
    std::vector<Row> rows;
    std::vector<Group> groups;
};

/// The rows one owner can put into one wave: its current token, plus its draft when one is pending and it still has
/// two outputs to produce.  `Group::count` is 1 or 2 for exactly this reason.
///
/// ONE number, three users: the row cap a plan is built under (`make_plan`'s `max_rows`), the batch window the engine
/// builds for it (`Verifier::init`'s `max_t`, capped in use by `kVerifyMaxT`), and the pricing of that window.  A wave
/// of `kOwnerWaveRows * owners` rows and a window smaller than that is not a smaller batch - it is a plan the verifier
/// cannot run, which is what stopped the Orin run of candidate 4aeced3a7 (`verify: batch rows out of range
/// (init_slots)` after a wave of four rows over two owners).
inline constexpr uint32_t kOwnerWaveRows = 2;

/// The rows one wave can submit for `owners` owners, and therefore the rows the batch window must hold.
inline constexpr size_t wave_row_capacity(size_t owners) { return (size_t) kOwnerWaveRows * owners; }

enum class Error {
    none,
    owner_count,
    row_limit,
    invalid_owner,
    duplicate_slot,
    invalid_token,
    invalid_position,
    invalid_target,
    malformed_plan,
};

struct Result {
    uint32_t slot = 0;
    uint64_t generation = 0;
    uint32_t accepted_rows = 0;
    // Current token plus the accepted draft, if any. A rejected target replacement remains pending in `next`.
    std::array<int32_t, 2> emitted{{-1, -1}};
    uint32_t emitted_count = 0;
    int32_t next = -1;           // next input to consume; after rejection it is row 0's target sample
    int64_t committed_cells = 0; // end position after the accepted input prefix (not necessarily all emitted tokens)
    bool accepted_draft = false;
    bool terminal = false;
    bool done = false;
};

inline bool contains(const int32_t* ids, size_t count, int32_t token) {
    return ids != nullptr && std::find(ids, ids + count, token) != ids + count;
}

inline bool make_plan(const OwnerInput* owners, size_t owner_count, int64_t vocab,
                      size_t max_rows, const int32_t* eos_ids, size_t eos_count,
                      Plan& out, Error& error) {
    out = {};
    error = Error::none;
    if (owners == nullptr || owner_count == 0 || owner_count > 4) {
        error = Error::owner_count;
        return false;
    }
    if (max_rows == 0) {
        error = Error::row_limit;
        return false;
    }
    if (vocab <= 0 || (eos_count != 0 && eos_ids == nullptr)) {
        error = Error::invalid_token;
        return false;
    }
    for (size_t i = 0; i < eos_count; ++i) {
        if (eos_ids[i] < 0 || eos_ids[i] >= vocab) {
            error = Error::invalid_token;
            return false;
        }
    }

    size_t needed = 0;
    for (size_t i = 0; i < owner_count; ++i) {
        const auto& owner = owners[i];
        if (owner.slot >= 4 || owner.generation == 0 || owner.remaining == 0) {
            error = Error::invalid_owner;
            return false;
        }
        for (size_t j = 0; j < i; ++j) {
            if (owners[j].slot == owner.slot) {
                error = Error::duplicate_slot;
                return false;
            }
        }
        if (owner.position < 0 || owner.position >= std::numeric_limits<int32_t>::max() - 1) {
            error = Error::invalid_position;
            return false;
        }
        if (owner.current < 0 || owner.current >= vocab ||
            (owner.has_draft && (owner.draft < 0 || owner.draft >= vocab))) {
            error = Error::invalid_token;
            return false;
        }
        const bool can_speculate = owner.has_draft && owner.remaining >= 2 &&
                                   !contains(eos_ids, eos_count, owner.current);
        needed += can_speculate ? 2 : 1;
    }
    if (needed > max_rows) {
        error = Error::row_limit;
        return false;
    }

    out.rows.reserve(needed);
    out.groups.reserve(owner_count);
    for (size_t i = 0; i < owner_count; ++i) {
        const auto& owner = owners[i];
        const bool can_speculate = owner.has_draft && owner.remaining >= 2 &&
                                   !contains(eos_ids, eos_count, owner.current);
        const uint32_t count = can_speculate ? 2u : 1u;
        const size_t first = out.rows.size();
        out.groups.push_back(Group{owner.slot, owner.generation, first, count, owner.position,
                                   owner.seed, (uint64_t) owner.position, owner.current, owner.draft,
                                   owner.remaining});
        out.rows.push_back(Row{owner.slot, owner.generation, 0, owner.position,
                               (uint64_t) owner.position, owner.current});
        if (count == 2) {
            out.rows.push_back(Row{owner.slot, owner.generation, 1, owner.position + 1,
                                   (uint64_t) owner.position + 1, owner.draft});
        }
    }
    return true;
}

inline bool resolve(const Plan& plan, const int32_t* target_samples, size_t sample_count,
                    int64_t vocab, const int32_t* eos_ids, size_t eos_count,
                    std::vector<Result>& out, Error& error) {
    out.clear();
    error = Error::none;
    if (vocab <= 0 || plan.groups.empty() || plan.groups.size() > 4 || plan.rows.empty() ||
        (sample_count && target_samples == nullptr) || sample_count != plan.rows.size() ||
        (eos_count && eos_ids == nullptr)) {
        error = Error::malformed_plan;
        return false;
    }
    for (size_t i = 0; i < eos_count; ++i) {
        if (eos_ids[i] < 0 || eos_ids[i] >= vocab) {
            error = Error::invalid_token;
            return false;
        }
    }
    for (size_t i = 0; i < sample_count; ++i) {
        if (target_samples[i] < 0 || target_samples[i] >= vocab) {
            error = Error::invalid_target;
            return false;
        }
    }
    out.reserve(plan.groups.size());
    size_t next_row = 0;
    std::array<bool, 4> seen_slots{};
    for (const auto& group : plan.groups) {
        if (group.slot >= 4 || seen_slots[group.slot] || group.first != next_row || group.count == 0 || group.count > 2 ||
            group.first > plan.rows.size() || group.count > plan.rows.size() - group.first || group.generation == 0 ||
            group.remaining == 0 || group.current < 0 || group.current >= vocab ||
            (group.count == 2 && (group.draft < 0 || group.draft >= vocab || group.remaining < 2)) ||
            group.position < 0 || group.position >= std::numeric_limits<int32_t>::max() - 1 ||
            group.position > std::numeric_limits<int64_t>::max() - group.count ||
            (group.count == 2 && contains(eos_ids, eos_count, group.current))) {
            out.clear();
            error = Error::malformed_plan;
            return false;
        }
        seen_slots[group.slot] = true;
        const Row& first = plan.rows[group.first];
        if (first.slot != group.slot || first.generation != group.generation || first.local != 0 ||
            first.position != group.position || first.token != group.current ||
            first.philox_counter != (uint64_t) group.position || group.coupled_counter != (uint64_t) group.position) {
            out.clear();
            error = Error::malformed_plan;
            return false;
        }
        if (group.count == 2) {
            const Row& second = plan.rows[group.first + 1];
            if (second.slot != group.slot || second.generation != group.generation || second.local != 1 ||
                second.position != group.position + 1 || second.philox_counter != (uint64_t) (group.position + 1) ||
                second.token != group.draft) {
                out.clear();
                error = Error::malformed_plan;
                return false;
            }
        }
        next_row += group.count;
        const bool accepted = group.count == 2 && target_samples[group.first] == group.draft;
        const uint32_t keep = accepted ? 2u : 1u;
        Result result;
        result.slot = group.slot;
        result.generation = group.generation;
        result.accepted_rows = keep;
        result.emitted[0] = group.current;
        result.emitted_count = 1;
        if (accepted) {
            result.emitted[1] = group.draft;
            result.emitted_count = 2;
        }
        // A rejected target sample is the replacement pending input, not an emitted token yet. Like serial decode,
        // it is counted and committed only when a later wave consumes it. This keeps output, KV occupancy, EOS and
        // max_new boundaries execution-equivalent.
        result.next = target_samples[group.first + (accepted ? 1 : 0)];
        result.committed_cells = group.position + keep;
        result.accepted_draft = accepted;
        for (uint32_t i = 0; i < result.emitted_count; ++i)
            result.terminal = result.terminal || contains(eos_ids, eos_count, result.emitted[i]);
        result.done = result.terminal || result.emitted_count >= group.remaining;
        out.push_back(result);
    }
    if (next_row != plan.rows.size()) {
        out.clear();
        error = Error::malformed_plan;
        return false;
    }
    return true;
}

} // namespace strata::core::sampled_mtp
