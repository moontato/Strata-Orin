// include/strata/program/orin_shared_serve_checkpoints.hpp - the opt-in checkpoint chain for one Orin
// shared-KV owner. It reuses the policy helpers from the ordinary conversation cache; it does not replace them.
//
// The chain is per owner slot. A record is a completed prefix, the physical pool pages that held it, and the
// model running state needed to resume from that prefix. A selection is only allowed for the same slot and
// generation, and only when the prompt's first checkpoint cells are byte-for-byte the checkpoint IDs. Deeper
// records are abandoned before a restore because their physical suffix is released. Learned divergence targets
// are kept for the lease and reset with it; nothing is inherited across slots, owners or generations.
#pragma once

#include "strata/core/checkpoint_policy.hpp"
#include "strata/program/conv_cache.hpp"

#include <algorithm>
#include <cstdint>
#include <limits>
#include <stdexcept>
#include <vector>

namespace strata::program::orin_shared_serve {

struct ServingCheckpointRecord {
    uint32_t cells = 0;
    std::vector<int32_t> ids;
    std::vector<uint32_t> pages;
    std::vector<uint8_t> gdn, ple, tails, dead, block_pos;
    int64_t next = -1;
    bool next_biased = false;
    bool next_sampled = false;
    uint64_t stamp = 0;
    // The pictures these cells hold, in prompt order.  A record with no picture holds none; a record taken over a
    // picture names it, and reuse across that picture needs the same identity.  The ledger stores them; only the
    // serving adapter compares them, so a text-only chain carries empty vectors and the same bytes it did.
    std::vector<uint64_t> image_keys;
    // The final trunk residual needed to repair the draft boundary. Empty for non-MTP or older records.
    std::vector<float> mtp_last_R;

    size_t bytes() const {
        return ids.capacity() * sizeof(int32_t) + pages.capacity() * sizeof(uint32_t) + image_keys.capacity() * sizeof(uint64_t) +
               mtp_last_R.capacity() * sizeof(float) + gdn.capacity() + ple.capacity() + tails.capacity() + dead.capacity() + block_pos.capacity();
    }
};

struct ServingCheckpointConfig {
    bool enabled = false;
    uint32_t interval = 4096;
    uint32_t slots = 3;
    uint32_t min_target = 2048;
    // The token that opens a chat turn, and the only cell a checkpoint is placed at on its own: the id 248045, the
    // chat template's <|im_start|>, which is what --serve names for the same job (generate.cpp:1201-1203) and what
    // it searches for when it splits a prompt read at the last one of them and checkpoints there
    // (generate.cpp:25772-25779), and the same search its batch read makes (generate.cpp:23440-23445).  A checkpoint
    // belongs just before it: everything the next turn of this conversation will send again, and none of the reply
    // the next turn will re-render.  A negative value asks for no boundary checkpoint at all.
    int64_t turn_token = 248045;
};

struct ServingCheckpointSelection {
    uint32_t cells = 0;
    uint32_t freed_pages = 0;
    std::vector<uint32_t> pages;
    std::vector<uint64_t> image_keys;   // what those cells hold, carried to the caller that judges reuse
};

enum class ServingCheckpointSave { none, exact, new_record };

class ServingCheckpointChain {
public:
    ServingCheckpointConfig config;
    std::vector<ServingCheckpointRecord> records;
    strata::core::checkpoint_policy::Learned policy;

    const std::vector<int64_t>& targets() const { return policy.targets; }
};

class ServingCheckpointManager {
public:
    explicit ServingCheckpointManager(uint32_t owners, ServingCheckpointConfig config) : config_(config) {
        if (config.enabled && (config.slots < 2 || config.slots > 4 || !config.interval || !config.min_target))
            throw std::invalid_argument("invalid Orin serving checkpoint configuration");
        chains_.resize(owners);
        for (auto& c : chains_) c.config = config;
    }

    bool enabled() const { return config_.enabled; }
    uint32_t owners() const { return (uint32_t) chains_.size(); }
    // The turn-opening token this chain checkpoints at, or negative when the chain takes no turn boundary.
    int64_t turn_token() const { return config_.turn_token; }

    void reset(uint32_t slot) {
        if (slot >= chains_.size()) throw std::out_of_range("checkpoint chain slot");
        chains_[slot] = ServingCheckpointChain{config_, {}, {}};
    }

    bool select(uint32_t slot, const std::vector<int64_t>& prompt, uint32_t current_cells,
                ServingCheckpointSelection& out) const {
        out = {};
        if (!enabled() || slot >= chains_.size()) return false;
        const auto& records = chains_[slot].records;
        for (size_t i = 0; i < records.size(); ++i) {
            const auto& r = records[i];
            if (r.ids.empty() || r.ids.size() != r.cells || r.pages.size() != pages(r.cells)) return false;
            if (r.cells >= current_cells || r.ids.size() > prompt.size()) continue;
            // A record taken at a chat turn - before that turn's reply was decoded - names no next token: -1 says
            // nothing was ever decoded from its last cell.  Such a record may only stand for a prefix this request
            // still has to prefill.  Handed to a request that reuses every one of its cells, the run would go
            // straight to decode() with an owner whose next token is -1, and decode() refuses that; requiring one
            // prompt cell past the record is what guarantees a prefill and its grow_step run first and leave a real
            // next token behind (prefill_unit's last unit, orin_shared_serve_cuda.hpp).
            if (r.next < 0 && r.cells >= prompt.size()) continue;
            if (std::equal(r.ids.begin(), r.ids.end(), prompt.begin()))
                out = ServingCheckpointSelection{r.cells, pages(current_cells) - pages(r.cells), r.pages, r.image_keys};
        }
        return out.cells != 0;
    }

    const ServingCheckpointRecord* record(uint32_t slot, uint32_t cells) const {
        if (slot >= chains_.size()) return nullptr;
        const auto& records = chains_[slot].records;
        auto it = std::lower_bound(records.begin(), records.end(), cells,
                                   [](const ServingCheckpointRecord& r, uint32_t c) { return r.cells < c; });
        return it != records.end() && it->cells == cells ? &*it : nullptr;
    }

    void record_restored(uint32_t slot, uint32_t cells, uint32_t current_cells) {
        if (!enabled() || slot >= chains_.size()) return;
        auto& records = chains_[slot].records;
        auto it = std::lower_bound(records.begin(), records.end(), cells,
                                   [](const ServingCheckpointRecord& r, uint32_t c) { return r.cells < c; });
        if (it == records.end() || it->cells != cells) return;
        records.erase(it + 1, records.end());
        records.back().stamp = stamp(slot);
        auto& policy = chains_[slot].policy;
        policy.keep_through((int64_t) cells);
        if (cells < current_cells) policy.observe((int64_t) cells, (int64_t) config_.min_target);
    }

    // `turn_boundary` asks the question for a chat-turn boundary instead of for a run's end: see the rule below.
    // The two-arg form is the rule a completed run is judged by, unchanged.
    ServingCheckpointSave save_decision(uint32_t slot, uint32_t cells, bool turn_boundary = false) const {
        if (!enabled() || slot >= chains_.size() || !cells) return ServingCheckpointSave::none;
        const auto& chain = chains_[slot];
        if (chain.records.empty()) return ServingCheckpointSave::new_record;
        const uint32_t last = chain.records.back().cells;
        if (last == cells) return ServingCheckpointSave::exact;
        if (cells < last) return ServingCheckpointSave::none;
        // A chat-turn boundary is the cell the next turn of this conversation reads from, so it is not judged by the
        // cadence that spaces ordinary snapshots: a conversation whose first turn is 39 cells long has a reuse point
        // at 39 cells, and waiting `interval` cells past the last record would leave the shortest conversations -
        // the common case - with no record at all.  What still applies to a boundary: it must be deeper than the
        // newest record (a shallower one would push a deeper record out of a bounded chain and this request could
        // not restore from it either), and the same chain budget bounds how many records a chain holds.
        if (turn_boundary) return ServingCheckpointSave::new_record;
        const auto& targets = chain.targets();
        if (std::find(targets.begin(), targets.end(), (int64_t) cells) != targets.end())
            return ServingCheckpointSave::new_record;
        if (cells >= config_.min_target && cells >= last + config_.interval)
            return ServingCheckpointSave::new_record;
        return ServingCheckpointSave::none;
    }

    // Insert first, then apply the normal chain budget. This matches the conversation cache: the checkpoint just
    // saved is the newest item, and the policy chooses which older non-root item leaves to make room.
    std::vector<uint32_t> insert(uint32_t slot, ServingCheckpointRecord record) {
        if (!enabled() || slot >= chains_.size()) return {};
        // -1 is a record's legitimate "no next token here": a checkpoint taken at a chat boundary has prefilled
        // up to that cell and decoded nothing from it.  select() is what keeps such a record from ever being handed
        // to a run that would decode straight from it.
        if (record.cells == 0 || record.ids.size() != record.cells ||
            record.pages.size() != pages(record.cells) || record.next < -1)
            throw std::invalid_argument("invalid Orin serving checkpoint record");
        auto& records = chains_[slot].records;
        auto it = std::lower_bound(records.begin(), records.end(), record.cells,
                                   [](const ServingCheckpointRecord& r, uint32_t c) { return r.cells < c; });
        record.stamp = stamp(slot);
        if (it != records.end() && it->cells == record.cells) *it = std::move(record);
        else records.insert(it, std::move(record));
        return evict_over_cap(slot);
    }

    // The ordinary chain victim rules: root stays, the newest item stays, and adaptive learned targets decide which
    // non-newest item is furthest from a point this lease already had to replay. Without targets this is upstream LRU.
    std::vector<uint32_t> evict_over_cap(uint32_t slot) {
        std::vector<uint32_t> gone;
        if (!enabled() || slot >= chains_.size()) return gone;
        auto& records = chains_[slot].records;
        while (records.size() > config_.slots) {
            std::vector<int64_t> lens;
            std::vector<uint64_t> stamps;
            lens.reserve(records.size());
            stamps.reserve(records.size());
            for (const auto& r : records) { lens.push_back((int64_t) r.cells); stamps.push_back(r.stamp); }
            const auto& targets = chains_[slot].targets();
            const size_t v = conv_cache::adaptive_victim(lens.data(), stamps.data(), records.size(),
                                                         (int64_t) config_.slots, nullptr, nullptr,
                                                         targets.data(), targets.size());
            if (v >= records.size()) break;
            gone.push_back(records[v].cells);
            records.erase(records.begin() + (std::ptrdiff_t) v);
        }
        return gone;
    }

    void touch(uint32_t slot, uint32_t cells) {
        auto& records = chains_[slot].records;
        auto it = std::lower_bound(records.begin(), records.end(), cells,
                                   [](const ServingCheckpointRecord& r, uint32_t c) { return r.cells < c; });
        if (it != records.end() && it->cells == cells) it->stamp = stamp(slot);
    }

    const std::vector<ServingCheckpointRecord>& checkpoints(uint32_t slot) const {
        return chains_.at(slot).records;
    }

    const std::vector<int64_t>& targets(uint32_t slot) const { return chains_.at(slot).targets(); }
    int64_t observed(uint32_t slot) const { return chains_.at(slot).policy.observed; }
    int64_t repeats(uint32_t slot) const { return chains_.at(slot).policy.repeats; }
    int64_t ignored_shallow(uint32_t slot) const { return chains_.at(slot).policy.ignored_shallow; }

    size_t bytes(uint32_t slot) const {
        size_t total = 0;
        if (slot < chains_.size()) for (const auto& r : chains_[slot].records) total += r.bytes();
        return total;
    }

private:
    static uint32_t pages(uint32_t cells) {
        constexpr uint32_t block = 4;
        return cells / block + (cells % block != 0);
    }

    uint64_t stamp(uint32_t slot) {
        if (stamp_ == std::numeric_limits<uint64_t>::max())
            throw std::overflow_error("Orin serving checkpoint stamps exhausted");
        (void) slot;
        return ++stamp_;
    }

    ServingCheckpointConfig config_;
    std::vector<ServingCheckpointChain> chains_;
    uint64_t stamp_ = 0;
};

enum class ServingReuse { exact, checkpoint, refused };

// select() uses an exclusive ceiling: prompt.size() admits at most prompt.size()-1 cells.
inline ServingReuse select_serving_reuse(const ServingCheckpointManager* checkpoints, uint32_t slot,
    const std::vector<int64_t>& prompt, uint32_t current, uint32_t picture_ceiling,
    bool exact, bool bias, bool next_biased, ServingCheckpointSelection& selected,
    bool logprobs = false, bool sampled = false, bool next_sampled = false) {
    selected = {};
    if (prompt.empty()) return ServingReuse::refused;
    const bool unsafe_exact = exact && current == prompt.size() &&
        (bias || next_biased || logprobs || sampled || next_sampled);
    if (exact && !unsafe_exact) return ServingReuse::exact;
    if (!checkpoints) return ServingReuse::refused;
    uint32_t ceiling = std::min(current, picture_ceiling);
    if (bias || logprobs || sampled || unsafe_exact) ceiling = std::min(ceiling, static_cast<uint32_t>(prompt.size()));
    if (!checkpoints->select(slot, prompt, ceiling, selected)) return ServingReuse::refused;
    if (selected.cells == prompt.size()) {
        const auto* record = checkpoints->record(slot, selected.cells);
        if (!record) return ServingReuse::refused;
        if (record->next_biased || record->next_sampled) {
            ceiling = std::min(ceiling, static_cast<uint32_t>(prompt.size()));
            if (!checkpoints->select(slot, prompt, ceiling, selected)) return ServingReuse::refused;
        }
    }
    return ServingReuse::checkpoint;
}

} // namespace strata::program::orin_shared_serve
