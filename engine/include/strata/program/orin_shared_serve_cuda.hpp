// Serialized execution adapter; the caller owns model and CUDA resources.
#pragma once

#include "strata/program/orin_four_slot_cuda.hpp"
#include "strata/program/orin_shared_serve.hpp"
#include "strata/program/orin_shared_serve_checkpoints.hpp"
#ifdef STRATA_ORIN_CANONICAL_BOUNDARY_EXPERIMENT
#include "strata/program/orin_canonical_boundary_experiment.hpp"
#endif
#include <algorithm>
#include <array>
#include <cstdint>
#include <cstdio>
#include <functional>
#include <memory>
#include <new>
#include <optional>
#include <stdexcept>
#include <type_traits>
#include <string_view>
#include <utility>
#include <vector>

namespace strata::program::orin_shared_serve_cuda {
using orin_four_slot::MapTransaction;
using orin_four_slot::Pool;
using orin_four_slot::SessionState;
using orin_shared_serve::Error;
using orin_shared_serve::ServingCheckpointConfig;
using orin_shared_serve::ServingCheckpointManager;
using orin_shared_serve::ServingCheckpointRecord;
using orin_shared_serve::ServingCheckpointSave;
using orin_shared_serve::ServingCheckpointSelection;

// reset(slot, session) resets private model state; this adapter clears the map.
// prefill(slot, session, tokens, count, absolute_pos) executes one prompt chunk.
// step(slot, session, token, absolute_pos, next_out) executes and commits the
// model's one-token verifier window. The adapter fences both callbacks before
// publishing ledger/history; next_out is the next greedy choice, not a token
// already evaluated. memory(label) checks headroom; witness reports a fenced
// growth after publication (never use it to dispatch work or produce wire output).
template<class Reset, class Prefill, class Step, class Memory, class Witness>
class Adapter {
    struct Owner {
        Pool::Handle handle;
        std::vector<int64_t> history;
        int64_t next = -1;
    };
    struct RunCheckpoint {
        bool selected = false;
        bool restored = false;
        uint32_t cells = 0;
        std::vector<uint32_t> pages;
        std::unique_ptr<uint32_t[]> released_pages;
        uint32_t released_page_count = 0;
        uint32_t recycled_pages = 0;
    };
    using CheckpointAdmission = std::function<bool(uint32_t, const SessionState&, uint32_t)>;
    using CheckpointSave = std::function<bool(uint32_t, const SessionState&, const std::vector<int32_t>&,
                                             std::vector<uint8_t>&, std::vector<uint8_t>&, std::vector<uint8_t>&,
                                             std::vector<uint8_t>&, std::vector<uint8_t>&)>;
    using CheckpointRestore = std::function<bool(uint32_t, SessionState&, const std::vector<int32_t>&,
                                                const std::vector<uint8_t>&, const std::vector<uint8_t>&,
                                                const std::vector<uint8_t>&, const std::vector<uint8_t>&,
                                                const std::vector<uint8_t>&, uint64_t)>;
    Pool& pool_;
    const std::array<SessionState*, Pool::slot_count> views_;
    Reset reset_;
    Prefill prefill_;
    Step step_;
    Memory memory_;
    Witness witness_;
    std::vector<int32_t> staging_;
    std::array<Owner, Pool::slot_count> owners_{};
    std::vector<int64_t> prompt_;
    Pool::Handle run_{};
    RunCheckpoint run_checkpoint_{};
    uint32_t limit_ = 0;
    int64_t vocab_ = 0;
    std::optional<ServingCheckpointManager> checkpoints_;
    CheckpointAdmission admit_checkpoint_;
    CheckpointSave save_checkpoint_;
    CheckpointRestore restore_checkpoint_;
    static constexpr uint32_t chunk_ = 1024;

    static uint32_t pages(uint32_t cells) {
        return cells / Pool::block_cells + (cells % Pool::block_cells != 0);
    }
    bool check_memory(const char* point, uint64_t extra = 0) {
        if constexpr (std::is_invocable_r_v<bool, Memory, const char*, uint64_t>) return memory_(point, extra);
        else return memory_(point);
    }
    bool live(uint32_t slot, uint64_t gen) const {
        return slot < owners_.size() && owners_[slot].handle.generation == gen && pool_.valid(owners_[slot].handle);
    }
    bool active(uint32_t slot, uint64_t gen) const {
        return run_.slot == slot && run_.generation == gen && live(slot, gen);
    }
    void end_run() {
        run_ = {};
        prompt_.clear();
        run_checkpoint_ = {};
    }
    void clear_slot(uint32_t slot, MapTransaction& tx) {
        auto& s = *views_[slot];
        std::fill(staging_.begin(), staging_.end(), -1);
        if (!s.qsa_states || s.qsa_alloc <= 0) tx.fail("serving reset missing QSA state");
        for (int64_t j = 0; j < s.qsa_alloc; ++j) {
            const auto& q = s.qsa_states[s.qsa_ord0 + j];
            if (!q.page_table || q.n_pages != static_cast<int64_t>(staging_.size()) ||
                q.n_slots != pool_.physical_page_count() ||
                cudaMemcpy(q.page_table, staging_.data(), staging_.size() * sizeof(int32_t),
                           cudaMemcpyHostToDevice) != cudaSuccess) tx.fail("serving clear map");
        }
        if (!reset_(slot, s)) tx.fail("serving reset session");
    }
    bool validate_checkpoint_pages(Pool::Handle handle, const std::vector<uint32_t>& selected) {
        const uint32_t committed = pool_.committed_pages(handle);
        if (selected.size() > committed) return false;
        for (uint32_t i = 0; i < selected.size(); ++i) {
            uint32_t page = 0;
            if (!pool_.page(handle, i, page) || page != selected[i]) return false;
        }
        return true;
    }
    void count_checkpoint_reuse(Pool::Ticket ticket, uint32_t begin, uint32_t end) {
        if (!run_checkpoint_.restored || !run_checkpoint_.released_page_count) return;
        const auto* first = run_checkpoint_.released_pages.get();
        const auto* last = first + run_checkpoint_.released_page_count;
        for (uint32_t i = begin; i < end; ++i) {
            uint32_t page = 0;
            if (!pool_.pending_page(ticket, i, page)) orin_four_slot::failstop("checkpoint reuse page missing");
            if (std::binary_search(first, last, page)) ++run_checkpoint_.recycled_pages;
        }
    }
    bool restore_selected_checkpoint(uint32_t slot, uint64_t gen) {
        if (!active(slot, gen) || !checkpoints_ || !run_checkpoint_.selected || run_checkpoint_.restored) return false;
        auto& owner = owners_[slot];
        const uint32_t current = pool_.cells(owner.handle);
        const auto* saved = checkpoints_->record(slot, run_checkpoint_.cells);
        if (current != owner.history.size() || !saved || !run_checkpoint_.cells || run_checkpoint_.cells >= current ||
            saved->ids.size() != saved->cells || saved->pages != run_checkpoint_.pages || !restore_checkpoint_) {
            orin_four_slot::failstop("selected serving checkpoint changed");
        }
        if (!validate_checkpoint_pages(owner.handle, saved->pages))
            orin_four_slot::failstop("serving checkpoint page identity changed");
        Pool::Ticket ticket;
        const uint32_t old_pages = pages(current);
        const uint32_t target_pages = pages(run_checkpoint_.cells);
        const uint32_t suffix_pages = old_pages - target_pages;
        if (run_checkpoint_.released_page_count != suffix_pages ||
            !check_memory("before serving checkpoint restore", uint64_t(suffix_pages) * sizeof(uint32_t))) return false;
        for (uint32_t i = 0; i < suffix_pages; ++i) {
            uint32_t page = 0;
            if (!pool_.page(owner.handle, target_pages + i, page) || page != run_checkpoint_.released_pages[i])
                orin_four_slot::failstop("checkpoint suffix page identity changed");
        }
        if (!pool_.checkpoint_restore(owner.handle, run_checkpoint_.cells, ticket)) return false;
        // Keep the receipt in logical-page order through identity validation;
        // replay accounting uses binary_search after the restore reservation.
        if (suffix_pages)
            std::sort(run_checkpoint_.released_pages.get(), run_checkpoint_.released_pages.get() + suffix_pages);
        MapTransaction tx(pool_, ticket);
        if (target_pages < old_pages) tx.clear_suffix(*views_[slot], old_pages, staging_);
        if (!restore_checkpoint_(slot, *views_[slot], saved->ids, saved->gdn, saved->ple, saved->tails,
                               saved->dead, saved->block_pos,
                               uint64_t(suffix_pages) * sizeof(uint32_t))) tx.fail("serving checkpoint state restore");
        tx.finish();
        checkpoints_->record_restored(slot, run_checkpoint_.cells, current);
        owner.history.resize(run_checkpoint_.cells);
        owner.next = saved->next;
        run_checkpoint_.restored = true;
        std::fprintf(stderr, "strata: Orin serving checkpoint restored slot=%u generation=%llu original_cells=%u "
                             "reused_cells=%u target_pages=%u freed_pages=%u chain_bytes=%zu targets=%zu\n",
                     slot, (unsigned long long) gen, current, run_checkpoint_.cells, target_pages,
                     old_pages - target_pages, checkpoints_->bytes(slot),
                     checkpoints_->targets(slot).size());
        return true;
    }
    bool save_completed_checkpoint(uint32_t slot, uint64_t gen) {
        if (!active(slot, gen) || !checkpoints_ || !checkpoints_->enabled() || !admit_checkpoint_ ||
            !save_checkpoint_) return false;
        auto& owner = owners_[slot];
        const uint32_t cells = pool_.cells(owner.handle);
        if (cells != owner.history.size() || owner.next < 0) return false;
        const auto decision = checkpoints_->save_decision(slot, cells);
        if (decision == ServingCheckpointSave::exact) {
            checkpoints_->touch(slot, cells);
            return true;
        }
        if (decision == ServingCheckpointSave::none) return true;
        if (!admit_checkpoint_(slot, *views_[slot], cells)) return false;
        ServingCheckpointRecord record;
        record.cells = cells;
        record.next = owner.next;
        record.ids.reserve(cells);
        for (const auto token : owner.history) {
            if (token < 0 || token > INT32_MAX) return false;
            record.ids.push_back((int32_t) token);
        }
        record.pages.reserve(pages(cells));
        for (uint32_t i = 0; i < pages(cells); ++i) {
            uint32_t page = 0;
            if (!pool_.page(owner.handle, i, page)) return false;
            record.pages.push_back(page);
        }
        if (!save_checkpoint_(slot, *views_[slot], record.ids, record.gdn, record.ple, record.tails,
                            record.dead, record.block_pos)) return false;
        const uint32_t saved_pages = (uint32_t) record.pages.size();
        const auto removed = checkpoints_->insert(slot, std::move(record));
        for (const auto gone : removed)
            std::fprintf(stderr, "strata: Orin serving checkpoint victim slot=%u generation=%llu cells=%u "
                                 "targets=%zu\n", slot, (unsigned long long) gen, gone,
                         checkpoints_->targets(slot).size());
        std::fprintf(stderr, "strata: Orin serving checkpoint saved slot=%u generation=%llu cells=%u pages=%u "
                             "chain=%zu chain_bytes=%zu targets=%zu\n", slot, (unsigned long long) gen, cells,
                     saved_pages, checkpoints_->checkpoints(slot).size(), checkpoints_->bytes(slot),
                     checkpoints_->targets(slot).size());
        return true;
    }
    bool grow_step(uint32_t slot, int64_t token) {
        auto& owner = owners_[slot];
        const uint32_t pos = pool_.cells(owner.handle);
        Pool::Ticket ticket;
        if (pos != owner.history.size() || !check_memory("before serving step") ||
            !pool_.grow(owner.handle, pos + 1, ticket)) return false;
        MapTransaction tx(pool_, ticket);
        const uint32_t old_pages = pages(pos), new_pages = pages(pos + 1);
        const auto nonidentity = tx.install(*views_[slot], old_pages, staging_);
        count_checkpoint_reuse(ticket, old_pages, new_pages);
        int64_t next = -1;
        if (!step_(slot, *views_[slot], token, pos, next) || next < 0 || next >= vocab_)
            tx.fail("serving step result");
        tx.finish();
        owner.history.push_back(token);
        owner.next = next;
        witness_(slot, owner.handle.generation, pos, pos + 1, nonidentity, pool_.allocated_pages());
        return check_memory("after serving step");
    }
public:
    Adapter(Pool& pool, const std::array<SessionState*, Pool::slot_count>& views,
            Reset reset, Prefill prefill, Step step, Memory memory, Witness witness,
            std::vector<int32_t> staging = {})
        : pool_(pool), views_(views), reset_(reset), prefill_(prefill), step_(step), memory_(memory), witness_(witness),
          staging_(std::move(staging)) {
        if (staging_.empty()) staging_.resize(pages(pool.geometry().per_slot), -1);
        if (pool.geometry().block != Pool::block_cells || staging_.size() != pages(pool.geometry().per_slot) ||
            std::any_of(views_.begin(), views_.end(), [](auto s) { return !s; }))
            throw std::invalid_argument("incompatible serving session views");
        prompt_.reserve(pool.geometry().per_slot);
        for (auto& owner : owners_) owner.history.reserve(pool.geometry().per_slot);
    }
    Adapter(const Adapter&) = delete;
    Adapter& operator=(const Adapter&) = delete;

    template<class Admit, class Save, class Restore>
    bool enable_checkpoints(ServingCheckpointConfig config, Admit admit, Save save, Restore restore) {
        if (run_.pool || checkpoints_ || !config.enabled) return false;
        try {
            checkpoints_.emplace(Pool::slot_count, config);
        } catch (const std::exception&) {
            checkpoints_.reset();
            return false;
        }
        admit_checkpoint_ = std::move(admit);
        save_checkpoint_ = std::move(save);
        restore_checkpoint_ = std::move(restore);
        return true;
    }
    bool checkpoints_enabled() const { return checkpoints_.has_value() && checkpoints_->enabled(); }
    std::vector<uint32_t> checkpoint_cells(uint32_t slot) const {
        std::vector<uint32_t> out;
        if (!checkpoints_) return out;
        for (const auto& r : checkpoints_->checkpoints(slot)) out.push_back(r.cells);
        return out;
    }
    std::vector<int64_t> checkpoint_targets(uint32_t slot) const {
        return checkpoints_ ? checkpoints_->targets(slot) : std::vector<int64_t>{};
    }

    bool create(uint32_t slot, uint64_t& gen) {
        Pool::Ticket ticket;
        Pool::Handle handle;
        if (run_.pool || slot >= owners_.size() || !check_memory("before serving create") ||
            !pool_.acquire(slot, 0, ticket, handle)) return false;
        MapTransaction tx(pool_, ticket);
        clear_slot(slot, tx);
        tx.finish();
        auto& owner = owners_[slot];
        owner.handle = handle;
        owner.history.clear();
        owner.next = -1;
        if (checkpoints_) checkpoints_->reset(slot);
        gen = handle.generation;
        return true;
    }
    bool drop(uint32_t slot, uint64_t gen) {
        if ((run_.pool && !active(slot, gen)) || !live(slot, gen) || !check_memory("before serving drop")) return false;
        auto& owner = owners_[slot];
        Pool::Ticket ticket;
        if (!pool_.release(owner.handle, ticket)) return false;
        MapTransaction tx(pool_, ticket);
        clear_slot(slot, tx);
        tx.finish();
        owner.handle = {};
        owner.history.clear();
        owner.next = -1;
        if (checkpoints_) checkpoints_->reset(slot);
        end_run();
        return true;
    }
    bool preflight(uint32_t slot, uint64_t gen, uint32_t max_new, std::string_view csv,
                   uint32_t capacity, int64_t vocab, Error& error, uint32_t& reused) {
        if (run_.pool || pool_.poisoned() || !check_memory("serving preflight"))
            orin_four_slot::failstop("invalid serving admission state");
        if (!live(slot, gen)) { error = Error::stale; return false; }
        const auto& owner = owners_[slot];
        const auto current = pool_.cells(owner.handle);
        if (current != owner.history.size() || (current && (owner.next < 0 || owner.next >= vocab)))
            orin_four_slot::failstop("serving history and ledger disagree");
        prompt_.clear();
        while (!csv.empty()) {
            const auto at = csv.find(',');
            int64_t token = -1;
            if (!orin_four_slot::number(csv.substr(0, at), token) || token < 0 || token >= vocab) {
                error = Error::invalid_request; return false;
            }
            if (prompt_.size() >= capacity || prompt_.size() >= pool_.geometry().per_slot) {
                error = Error::capacity; return false;
            }
            prompt_.push_back(token);
            if (at == csv.npos) break;
            csv.remove_prefix(at + 1);
            if (csv.empty()) { error = Error::invalid_request; return false; }
        }
        if (prompt_.empty() || !max_new) { error = Error::invalid_request; return false; }
        const uint32_t current_pages = pages(current);
        const bool exact = prompt_.size() >= current &&
                           std::equal(owner.history.begin(), owner.history.end(), prompt_.begin());
        run_checkpoint_ = {};
        uint32_t reused_cells = current;
        if (!exact) {
            if (!checkpoints_) { error = Error::prefix; return false; }
            ServingCheckpointSelection selected;
            if (!checkpoints_->select(slot, prompt_, current, selected)) { error = Error::prefix; return false; }
            if (!validate_checkpoint_pages(owner.handle, selected.pages))
                orin_four_slot::failstop("serving checkpoint page identity changed");
            reused_cells = selected.cells;
            run_checkpoint_.selected = true;
            run_checkpoint_.cells = selected.cells;
            run_checkpoint_.pages = std::move(selected.pages);
        }
        const uint64_t target = uint64_t(prompt_.size()) + max_new;
        if (target > capacity || target > pool_.geometry().per_slot) {
            run_checkpoint_ = {};
            error = Error::capacity; return false;
        }
        const uint32_t target_pages = pages(static_cast<uint32_t>(target));
        if (target_pages > current_pages + pool_.free_pages()) {
            run_checkpoint_ = {};
            error = Error::capacity; return false;
        }
        if (run_checkpoint_.selected) {
            const uint32_t suffix_pages = current_pages - pages(run_checkpoint_.cells);
            const uint64_t scratch_bytes = uint64_t(suffix_pages) * sizeof(uint32_t);
            if (scratch_bytes && !check_memory("before serving checkpoint page receipt", scratch_bytes)) {
                run_checkpoint_ = {};
                error = Error::capacity; return false;
            }
            if (suffix_pages) {
                run_checkpoint_.released_pages.reset(new (std::nothrow) uint32_t[suffix_pages]);
                if (!run_checkpoint_.released_pages) {
                    run_checkpoint_ = {};
                    error = Error::capacity; return false;
                }
                for (uint32_t i = 0; i < suffix_pages; ++i) {
                    if (!pool_.page(owner.handle, pages(run_checkpoint_.cells) + i,
                                    run_checkpoint_.released_pages[i]))
                        orin_four_slot::failstop("checkpoint suffix page identity missing");
                }
            }
            run_checkpoint_.released_page_count = suffix_pages;
        }
        // With one active request no other owner can acquire pages between this
        // rounded preflight and its bounded growth transactions. A selected checkpoint contracts first, and the
        // capacity check above accounts for the pages it releases before the run grows again.
        reused = reused_cells;
        limit_ = static_cast<uint32_t>(target);
        vocab_ = vocab;
        run_ = owner.handle;
        return true;
    }
    bool prefill_unit(uint32_t slot, uint64_t gen, std::string_view, bool& completed) {
        if (!active(slot, gen)) return false;
        if (run_checkpoint_.selected && !run_checkpoint_.restored && !restore_selected_checkpoint(slot, gen)) return false;
        auto& owner = owners_[slot];
        const uint32_t pos = pool_.cells(owner.handle);
        const uint32_t length = static_cast<uint32_t>(prompt_.size());
        if (pos != owner.history.size() || pos >= length) return false;
        completed = pos == length - 1;
        if (completed) return grow_step(slot, prompt_.back());
#ifdef STRATA_ORIN_CANONICAL_BOUNDARY_EXPERIMENT
        const auto boundary = orin_boundary_experiment::next(pos, length, chunk_, true);
        if (boundary.op == orin_boundary_experiment::Op::invalid) return false;
        if (boundary.op == orin_boundary_experiment::Op::verify) return grow_step(slot, prompt_[pos]);
        const uint32_t end = boundary.end;
#else
        const uint32_t end = pos + std::min(chunk_, length - 1 - pos);
#endif
        Pool::Ticket ticket;
        if (!check_memory("before serving prefill") || !pool_.grow(owner.handle, end, ticket)) return false;
        MapTransaction tx(pool_, ticket);
        const uint32_t old_pages = pages(pos), new_pages = pages(end);
        const auto nonidentity = tx.install(*views_[slot], old_pages, staging_);
        count_checkpoint_reuse(ticket, old_pages, new_pages);
        if (!prefill_(slot, *views_[slot], prompt_.data() + pos, end - pos, pos)) tx.fail("serving prefill result");
        tx.finish();
        owner.history.insert(owner.history.end(), prompt_.begin() + pos, prompt_.begin() + end);
        witness_(slot, gen, pos, end, nonidentity, pool_.allocated_pages());
        return check_memory("after serving prefill");
    }
    bool decode(uint32_t slot, uint64_t gen, int64_t& token) {
        if (!active(slot, gen)) return false;
        if (run_checkpoint_.selected && !run_checkpoint_.restored && !restore_selected_checkpoint(slot, gen)) return false;
        const auto& owner = owners_[slot];
        if (owner.history.size() < prompt_.size() || owner.history.size() >= limit_ ||
            owner.next < 0 || owner.next >= vocab_) return false;
        const auto candidate = owner.next;
        if (!grow_step(slot, candidate)) return false;
        token = candidate;
        return true;
    }
    bool finish_run(uint32_t slot, uint64_t gen, uint32_t occupied) {
        if (!active(slot, gen) || owners_[slot].history.size() != occupied ||
            pool_.cells(owners_[slot].handle) != occupied) return false;
        if (checkpoints_ && checkpoints_->enabled() && !save_completed_checkpoint(slot, gen)) return false;
        if (checkpoints_ && checkpoints_->enabled()) {
            const auto& targets = checkpoints_->targets(slot);
            std::fprintf(stderr, "strata: Orin serving checkpoint policy slot=%u generation=%llu targets=%zu "
                                 "target0=%lld target1=%lld observed=%lld repeats=%lld ignored_shallow=%lld\n",
                         slot, (unsigned long long) gen, targets.size(),
                         (long long) (targets.empty() ? 0 : targets[0]),
                         (long long) (targets.size() < 2 ? 0 : targets[1]),
                         (long long) checkpoints_->observed(slot), (long long) checkpoints_->repeats(slot),
                         (long long) checkpoints_->ignored_shallow(slot));
        }
        if (run_checkpoint_.restored)
            std::fprintf(stderr, "strata: Orin serving checkpoint replay slot=%u generation=%llu reused=%u "
                                 "freed_pages=%u recycled_pages=%u\n", slot, (unsigned long long) gen,
                         run_checkpoint_.cells, run_checkpoint_.released_page_count, run_checkpoint_.recycled_pages);
        end_run();
        return true;
    }
    bool cancel_generation(uint32_t slot, uint64_t gen) { return active(slot, gen) && drop(slot, gen); }
    bool shutdown_fence() {
        return !run_.pool && cudaDeviceSynchronize() == cudaSuccess && check_memory("serving shutdown fence");
    }
};

} // namespace strata::program::orin_shared_serve_cuda
