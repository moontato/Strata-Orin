// CUDA adapter for the explicit multi-owner sampled-MTP serving protocol.
// The serial shared-KV adapter remains the default and owns no part of this path.
#pragma once

#include "strata/core/layer.hpp"
#include "strata/core/mtp.hpp"
#include "strata/core/on_device.hpp"
#include "strata/core/orin_shared_kv_pool.hpp"
#include "strata/core/session.hpp"
#include "strata/core/verify.hpp"
#include "strata/prefill/prefill.hpp"
#include "strata/program/orin_four_slot_cuda.hpp"
#include "strata/program/orin_shared_mtp_batch.hpp"

#include <cuda_runtime.h>

#include <algorithm>
#include <array>
#include <chrono>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <functional>
#include <limits>
#include <stdexcept>
#include <string>
#include <string_view>
#include <thread>
#include <utility>
#include <vector>

namespace strata::program::orin_shared_mtp_cuda {

namespace four = strata::program::orin_four_slot;
namespace wire = strata::program::orin_shared_mtp_batch;
namespace sampled = strata::core::sampled_mtp;
using Pool = four::Pool;
using SessionState = strata::core::SessionState;
using Verifier = strata::core::Verifier;
using Prefill = strata::prefill::Prefill;
using MtpDrafter = strata::core::MtpDrafter;
using Error = wire::Error;
using Request = wire::Request;
using WaveOutput = wire::WaveOutput;

// All operations on this adapter are serialized by the wire pump. The target
// verifier is one multi-row window; each owner keeps an independent MTP state,
// penalty history and request generation. The shared page ledger still allows
// only one published map transaction at a time.
class Adapter {
public:
    // One wave's rows: every active owner's current token plus its draft.  The plan is built under this cap, the
    // verifier window the engine builds must hold it, and the window's pricing uses it - all three read this number,
    // because a plan the window cannot run is a fail-stop, not a smaller batch.  Candidate 4aeced3a7's Orin run died
    // exactly there: an eight-row cap, a two-row window, and a four-row wave refused inside stage_batch.
    static constexpr int kWaveRows = (int) sampled::kOwnerWaveRows * (int) Pool::slot_count;
    static_assert(kWaveRows == 8, "a sampled-MTP wave holds two rows for each of the four shared owners");
    static_assert(kWaveRows <= (int) strata::kernels::kVerifyNarrowT,
                  "a sampled-MTP wave's rows must fit the narrow batch window the engine's kernels are built for");

    using Reset = std::function<bool(unsigned, SessionState&)>;
    using Memory = std::function<bool(const char*, uint64_t)>;
    using RunRows = std::function<bool(const int*, int, const int32_t*, const int64_t*, int32_t*, std::string&)>;

private:
    struct Owner {
        Pool::Handle handle{};
        std::vector<int32_t> history;
        std::vector<int32_t> prompt;
        strata::kernels::SamplerParams sampling{};
        uint64_t generation = 0;
        uint32_t prompt_count = 0;
        uint32_t max_new = 0;
        uint32_t produced = 0;
        uint32_t reused = 0;
        uint32_t prefill_pos = 0;
        uint32_t reply_start = 0;
        int32_t next = -1;
        int32_t draft = -1;
        bool next_ready = false;
        bool has_draft = false;
        bool run_active = false;
        bool last_residual_valid = false;
    };

    Pool& pool_;
    std::array<SessionState*, Pool::slot_count> views_{};
    std::array<Prefill*, Pool::slot_count> prefill_{};
    std::array<MtpDrafter*, Pool::slot_count> mtp_{};
    std::array<float*, Pool::slot_count> last_R_{};
    Verifier& verifier_;
    const strata::core::ModelGeometry& draft_geometry_;
    Reset reset_;
    Memory memory_;
    RunRows run_rows_;
    std::vector<int32_t> map_;
    std::array<Owner, Pool::slot_count> owners_{};
    std::vector<int32_t> tokens_;
    std::vector<int64_t> positions_;
    std::vector<int> slots_;
    std::vector<int32_t> targets_;
    std::vector<int> keep_;
    std::vector<int32_t> mtp_next_;
    bool batch_active_ = false;
    bool witness_printed_ = false;
    // STRATA_MTP_WITNESS=1: name, per wave, the facts a sampled-parity reading needs - the draft the drafter
    // proposed, the target row's own sample for the same position, whether they agreed, and the sampling this
    // owner's state carries.  Unset: nothing is printed and the lane is byte-identical to the last release.
    bool wave_witness_ = false;
    uint64_t wave_witness_lines_ = 0;
    static constexpr uint64_t kWaveWitnessCap = 4096;   // a bounded log: the reading is a file, not an endless stream
    uint64_t verifier_calls_ = 0;
    uint64_t multi_owner_verifier_calls_ = 0;
    uint64_t multi_owner_verifier_rows_ = 0;
    uint64_t max_verifier_rows_ = 0;
    uint64_t mtp_chain_calls_ = 0;
    std::array<bool, Pool::slot_count> last_multi_owner_slots_{};
    std::array<uint64_t, Pool::slot_count> multi_owner_mtp_by_slot_{};
    uint64_t multi_owner_draft_attempts_ = 0;
    uint64_t multi_owner_drafts_accepted_ = 0;
    uint64_t multi_owner_drafts_rejected_ = 0;
    std::array<uint64_t, Pool::slot_count> multi_owner_draft_attempts_by_slot_{};
    int64_t hcn_ = 0;
    int64_t vocab_ = 0;
    uint32_t capacity_ = 0;
    int64_t prefill_chunk_ = 0;
    std::string err_;
    const char* refusal_ = nullptr;   // the boundary that refused the last backend call
    std::string detail_;              // the ledger counts that boundary compared, when the check had any

    // Read once, like the engine's other witness switches.
    static bool wave_witness_requested() {
        static const bool on = [] {
            const char* v = std::getenv("STRATA_MTP_WITNESS");
            // The two values the closed-profile guard admits, read the same way here: exactly "1" turns the witness on,
            // anything else (unset, "0", "1x", "2") leaves the lane silent, so a stray value cannot turn a measurement on
            // by accident and cannot turn it on twice.
            return v != nullptr && v[0] == '1' && v[1] == '\0';
        }();
        return on;
    }

    static uint32_t pages(uint32_t cells) {
        return cells / Pool::block_cells + (cells % Pool::block_cells != 0);
    }
    bool check_memory(const char* point, uint64_t extra = 0) {
        return memory_ && memory_(point, extra);
    }
    // Records the boundary that refused - and, for a ledger check, the counts that made it refuse - then returns
    // false so the caller's shape does not change.  The first refusal in a step wins: when one step calls another and
    // that one refuses, the report keeps the inner boundary rather than the wider condition that noticed it.
    bool refuse(const char* boundary, std::string detail = std::string()) {
        if (!refusal_) {
            refusal_ = boundary;
            detail_ = std::move(detail);
        }
        return false;
    }
    // Each pump-facing step starts with no refusal recorded, so a step's report describes that step alone.
    void begin_step() {
        refusal_ = nullptr;
        detail_.clear();
    }
    bool live(unsigned slot, uint64_t generation) const {
        return slot < owners_.size() && owners_[slot].generation == generation &&
               pool_.valid(owners_[slot].handle);
    }
    void clear_owner_run(Owner& owner) {
        owner.prompt.clear();
        owner.prompt_count = owner.max_new = owner.produced = owner.reused = 0;
        owner.prefill_pos = owner.reply_start = 0;
        owner.run_active = false;
        owner.next_ready = false;
        owner.has_draft = false;
        owner.last_residual_valid = false;
        owner.next = owner.draft = -1;
    }
    bool reset_mtp(unsigned slot) {
        if (slot >= mtp_.size() || !mtp_[slot] || !last_R_[slot]) return false;
        auto& drafter = *mtp_[slot];
        const strata::core::OnDevice on_device(drafter.device());
        if (!drafter.idle(err_)) return false;
        strata::core::qsa_state_zero(drafter.kv_state(), draft_geometry_, drafter.stream());
        if (cudaStreamSynchronize(drafter.stream()) != cudaSuccess || cudaDeviceSynchronize() != cudaSuccess) {
            err_ = "MTP owner reset fence failed";
            return false;
        }
        drafter.set_prompt_len(0);
        if (cudaMemsetAsync(last_R_[slot], 0, (size_t) hcn_ * sizeof(float), drafter.stream()) != cudaSuccess ||
            cudaStreamSynchronize(drafter.stream()) != cudaSuccess) {
            err_ = "MTP owner residual reset failed";
            return false;
        }
        return cudaDeviceSynchronize() == cudaSuccess;
    }
    void clear_full_map(unsigned slot, four::MapTransaction& tx) {
        std::fill(map_.begin(), map_.end(), -1);
        auto& session = *views_[slot];
        if (!session.qsa_states || session.qsa_alloc <= 0) tx.fail("sampled-MTP reset missing QSA state");
        for (int64_t j = 0; j < session.qsa_alloc; ++j) {
            const auto& q = session.qsa_states[session.qsa_ord0 + j];
            if (!q.kv_shared_q8 || !q.page_table || q.n_pages != (int64_t) map_.size() ||
                q.n_slots != pool_.physical_page_count() ||
                cudaMemcpy(q.page_table, map_.data(), map_.size() * sizeof(int32_t), cudaMemcpyHostToDevice) != cudaSuccess)
                tx.fail("sampled-MTP clear owner map");
        }
        if (!reset_ || !reset_(slot, session)) tx.fail("sampled-MTP reset owner session");
    }
    // One owner's ledger counts beside the counts this check expected, so a board report says what disagreed by how
    // much instead of only that something disagreed.
    std::string ledger_detail(unsigned slot, uint32_t expected_cells) const {
        const auto& owner = owners_[slot];
        return "owner=" + std::to_string(slot) + " generation=" + std::to_string(owner.generation) +
               " ledger_cells=" + std::to_string(pool_.cells(owner.handle)) +
               " expected_cells=" + std::to_string(expected_cells) +
               " written_cells=" + std::to_string(owner.history.size()) +
               " prompt_cursor=" + std::to_string(owner.prefill_pos) +
               " prompt_tokens=" + std::to_string(owner.prompt_count) +
               " ledger_pages=" + std::to_string(pool_.committed_pages(owner.handle)) +
               " expected_pages=" + std::to_string(pages(expected_cells)) +
               " pool_free_pages=" + std::to_string(pool_.free_pages());
    }
    // The same report for every owner a batch step grew cells for.
    std::string ledger_report(const std::vector<std::pair<unsigned, uint32_t>>& grew) const {
        std::string out;
        for (const auto& [slot, cells] : grew) {
            if (!out.empty()) out += " | ";
            out += ledger_detail(slot, cells);
        }
        return out;
    }
    // A suffix reclaim is a page operation while the ledger moves in cells, so a suffix report gives both sides of it:
    // the cells and pages the owner holds now, the cells and pages it would keep, how many pages that actually frees,
    // and how full the last page is.  Candidate aac05ab88 died on the Orin with the four-slot guard's bare
    // "bad logical checkpoint suffix" because a rejected draft that stayed inside the page it was written in has no
    // page to release; these are the numbers that say so.
    std::string suffix_detail(unsigned slot, uint32_t kept_cells) const {
        const auto& owner = owners_[slot];
        const uint32_t committed_cells = pool_.cells(owner.handle);
        const uint32_t committed_pages = pool_.committed_pages(owner.handle);
        const uint32_t kept_pages = pages(kept_cells);
        const uint32_t in_last_page = committed_cells % Pool::block_cells ? committed_cells % Pool::block_cells
                                                                         : Pool::block_cells;
        return "owner=" + std::to_string(slot) + " generation=" + std::to_string(owner.generation) +
               " committed_cells=" + std::to_string(committed_cells) + " kept_cells=" + std::to_string(kept_cells) +
               " committed_pages=" + std::to_string(committed_pages) + " kept_pages=" + std::to_string(kept_pages) +
               " pages_to_release=" + std::to_string(committed_pages > kept_pages ? committed_pages - kept_pages : 0) +
               " cells_in_last_page=" + std::to_string(in_last_page) +
               " written_cells=" + std::to_string(owner.history.size()) +
               " pool_free_pages=" + std::to_string(pool_.free_pages());
    }
    // The rows the verifier's batch window can actually hold: the window the engine built, capped by what this build's
    // kernels are compiled for.  The adapter compares a wave against this before it asks for the rows.
    int window_row_capacity() const {
        return std::min(verifier_.max_t(), (int) strata::kernels::kVerifyMaxT);
    }
    // What a wave asked for, per owner, against the window that has to hold it.
    std::string rows_detail(const sampled::Plan& plan) const {
        std::string per_owner;
        for (const auto& group : plan.groups) {
            if (!per_owner.empty()) per_owner += ",";
            per_owner += std::to_string(group.slot) + ":" + std::to_string(group.count);
        }
        return "rows=" + std::to_string(plan.rows.size()) + " window_rows=" + std::to_string(window_row_capacity()) +
               " window_limit=" + std::to_string(kWaveRows) + " owner_rows=" + per_owner +
               " verifier_max_t=" + std::to_string(verifier_.max_t()) +
               " kernel_window_max=" + std::to_string((int) strata::kernels::kVerifyMaxT);
    }
    // Phase one of a batch step: prove the whole group's page demand against the pool's free pages.  This reads the
    // ledger and changes nothing, so every owner's cells still mean the cells its rows have written.
    bool reserve_pages(const std::array<uint32_t, Pool::slot_count>& ends,
                       const std::array<bool, Pool::slot_count>& needed) {
        uint64_t extra = 0;
        for (unsigned slot = 0; slot < owners_.size(); ++slot) {
            if (!needed[slot]) continue;
            if (!live(slot, owners_[slot].generation)) return refuse("adapter: map reservation owner lease");
            const uint32_t current_pages = pool_.committed_pages(owners_[slot].handle);
            const uint32_t target_pages = pages(ends[slot]);
            if (target_pages > current_pages) extra += target_pages - current_pages;
        }
        if (extra > pool_.free_pages()) return refuse("adapter: map reservation page budget");
        return true;
    }
    // Phase two for a step whose rows run for several owners in one verifier window: the pool publishes one map
    // transaction at a time, so those cells must be committed before the window runs.  `grew` records what this step
    // added, which is what `restore_ledgers` takes back if the step refuses before its rows are committed.
    bool commit_reserved_maps(const std::array<uint32_t, Pool::slot_count>& ends,
                              const std::array<bool, Pool::slot_count>& needed,
                              std::vector<std::pair<unsigned, uint32_t>>& grew) {
        for (unsigned slot = 0; slot < owners_.size(); ++slot) {
            if (!needed[slot] || ends[slot] <= pool_.cells(owners_[slot].handle)) continue;
            auto& owner = owners_[slot];
            const uint32_t old_cells = pool_.cells(owner.handle);
            Pool::Ticket ticket;
            if (!pool_.grow(owner.handle, ends[slot], ticket))
                four::failstop("sampled-MTP aggregate page preflight diverged");
            four::MapTransaction tx(pool_, ticket);
            tx.install(*views_[slot], pages(old_cells), map_);
            tx.finish();
            grew.push_back({slot, old_cells});
        }
        return true;
    }
    // A batch step that committed cells and then refused before committing its rows must not leave the ledger
    // claiming K/V that no row wrote: the cells this step added go back to the pool.
    bool restore_ledgers(const std::vector<std::pair<unsigned, uint32_t>>& grew) {
        for (const auto& [slot, cells] : grew) {
            const uint32_t now = pool_.cells(owners_[slot].handle);
            if (now == cells) continue;
            if (!cells) continue;   // the pool contracts an owner to a positive cell count; zero is a release
            if (!contract_map(slot, cells))
                return refuse("adapter: ledger restore refused", suffix_detail(slot, cells));
        }
        return true;
    }
    bool contract_map(unsigned slot, uint32_t cells) {
        auto& owner = owners_[slot];
        const uint32_t old_cells = pool_.cells(owner.handle);
        if (cells == old_cells) return true;
        if (cells > old_cells)
            return refuse("adapter: contraction asks for more cells than the ledger holds", suffix_detail(slot, cells));
        const uint32_t old_pages = pages(old_cells), kept_pages = pages(cells);
        // Cells are contracted one at a time; a suffix is reclaimed a page at a time.  When the accepted prefix still
        // ends inside the page the rejected cell was written in, no page is released and the device map is already
        // right for every page the owner keeps, so there is no suffix to clear.  Asking for one is what made the
        // four-slot guard poison the ledger and stop the process on the Orin; the guard's own rule (a suffix must
        // shrink the page count) stays exactly as the serialized path relies on it - this step simply does not call
        // it without a page to release.
        if (kept_pages > old_pages)
            return refuse("adapter: contraction would grow the page map", suffix_detail(slot, cells));
        Pool::Ticket ticket;
        if (!pool_.checkpoint_restore(owner.handle, cells, ticket))
            return refuse("adapter: page contraction refused", suffix_detail(slot, cells));
        four::MapTransaction tx(pool_, ticket);
        if (kept_pages < old_pages) tx.clear_suffix(*views_[slot], old_pages, map_);
        tx.finish();
        return true;
    }
    void note_verifier_rows(const int* row_slots, int row_count) {
        if (!row_slots || row_count <= 0) four::failstop("sampled-MTP verifier witness has no rows");
        std::array<bool, Pool::slot_count> seen{};
        last_multi_owner_slots_.fill(false);
        uint32_t owners = 0;
        for (int i = 0; i < row_count; ++i) {
            if (row_slots[i] < 0 || (size_t) row_slots[i] >= seen.size())
                four::failstop("sampled-MTP verifier witness has an invalid owner");
            if (!seen[(size_t) row_slots[i]]) { seen[(size_t) row_slots[i]] = true; ++owners; }
        }
        ++verifier_calls_;
        max_verifier_rows_ = std::max<uint64_t>(max_verifier_rows_, (uint64_t) row_count);
        if (owners > 1) {
            ++multi_owner_verifier_calls_;
            multi_owner_verifier_rows_ += (uint64_t) row_count;
            last_multi_owner_slots_ = seen;
        }
    }
    bool save_residual(unsigned slot, const float* rows, uint32_t row) {
        if (slot >= last_R_.size() || !last_R_[slot] || !rows || row > (uint32_t) std::numeric_limits<int32_t>::max())
            return refuse("adapter: residual target is invalid");
        const size_t bytes = (size_t) hcn_ * sizeof(float);
        const float* source = rows + (size_t) row * (size_t) hcn_;
        if (cudaMemcpy(last_R_[slot], source, bytes, cudaMemcpyDeviceToDevice) != cudaSuccess) {
            err_ = "saving the sampled-MTP target residual failed";
            return false;
        }
        owners_[slot].last_residual_valid = true;
        return true;
    }
    bool set_sampling(unsigned slot, bool prompt_row = false) {
        auto& owner = owners_[slot];
        auto sampling = owner.sampling;
        if (prompt_row && !strata::kernels::penalty_counts_prompt(std::getenv("STRATA_PENALTY_PROMPT")))
            sampling.penalty_last_n = 0;
        verifier_.set_slot_sampling((int) slot, sampling);
        size_t begin = std::min<size_t>(owner.reply_start, owner.history.size());
        size_t count = owner.history.size() - begin;
        const size_t cap = (size_t) std::min(owner.sampling.penalty_last_n, 4096);
        if (count > cap) { begin += count - cap; count = cap; }
        const int32_t empty = -1;
        const int32_t* tail = count ? owner.history.data() + begin : &empty;
        verifier_.set_slot_history((int) slot, tail, (int64_t) count);
        return true;
    }
    bool set_mtp_history(unsigned slot, int32_t next) {
        auto& owner = owners_[slot];
        auto& drafter = *mtp_[slot];
        drafter.set_draft_sampling(owner.sampling);
        size_t begin = std::min<size_t>(owner.reply_start, owner.history.size());
        size_t count = owner.history.size() - begin;
        const size_t cap = (size_t) std::min(owner.sampling.penalty_last_n, 4096);
        if (count > cap) { begin += count - cap; count = cap; }
        const int32_t empty = -1;
        const int32_t* tail = count ? owner.history.data() + begin : &empty;
        drafter.set_draft_history(tail, (int64_t) count, next);
        return true;
    }
    bool on_prompt_chunk(unsigned slot, const float* rows, int64_t count, int64_t pos0, std::string& err) {
        if (slot >= owners_.size() || !owners_[slot].run_active || !rows || count <= 0 || pos0 < 0 ||
            (uint64_t) pos0 + (uint64_t) count >= owners_[slot].prompt.size()) {
            err = "sampled-MTP prompt callback is outside the accepted prompt";
            return false;
        }
        auto& owner = owners_[slot];
        mtp_next_.resize((size_t) count);
        for (int64_t i = 0; i < count; ++i)
            mtp_next_[(size_t) i] = owner.prompt[(size_t) (pos0 + i + 1)];
        if (!mtp_[slot]->prefill(rows, mtp_next_.data(), count, pos0, err, true))
            return refuse("adapter: owner-private drafter prompt prefill refused");
        const float* last = rows + (size_t) (count - 1) * (size_t) hcn_;
        if (cudaMemcpy(last_R_[slot], last, (size_t) hcn_ * sizeof(float), cudaMemcpyDeviceToDevice) != cudaSuccess) {
            err = "saving the sampled-MTP prompt residual failed";
            return false;
        }
        owner.last_residual_valid = true;
        return true;
    }
    bool launch_one_chain(unsigned slot, int T, const int32_t* target_rows, int64_t position, int accepted,
                          const float* residual_rows) {
        auto& owner = owners_[slot];
        auto& drafter = *mtp_[slot];
        if (!set_mtp_history(slot, owner.next)) return refuse("adapter: drafter history refused");
        drafter.set_source_R(residual_rows);
        if (!drafter.chain_launch(T, target_rows, position, accepted, nullptr, 0, 1, 1, err_))
            return refuse("adapter: drafter chain launch refused");
        int state = 0;
        const auto deadline = std::chrono::steady_clock::now() + std::chrono::seconds(20);
        while (state == 0) {
            state = drafter.chain_poll(err_);
            if (state == 0) {
                if (std::chrono::steady_clock::now() >= deadline)
                    four::failstop("sampled-MTP chain did not reach its fence within 20 seconds");
                std::this_thread::yield();
            }
        }
        if (state < 0 || drafter.chain_tok() == nullptr) return refuse("adapter: drafter chain reached no candidate");
        const int32_t candidate = drafter.chain_tok()[0];
        if (candidate < 0 || candidate >= vocab_) {
            err_ = "sampled-MTP drafter returned an invalid token";
            return false;
        }
        owner.draft = candidate;
        owner.has_draft = true;
        ++mtp_chain_calls_;
        if (last_multi_owner_slots_[slot]) ++multi_owner_mtp_by_slot_[slot];
        return true;
    }
    bool final_prompt_rows(const std::array<bool, Pool::slot_count>& needs_final, bool& ready) {
        std::vector<sampled::PromptTailRow> rows;
        std::array<uint32_t, Pool::slot_count> ends{};
        std::array<bool, Pool::slot_count> needed{};
        for (unsigned slot = 0; slot < owners_.size(); ++slot) {
            if (!needs_final[slot]) continue;
            auto& owner = owners_[slot];
            if (!owner.run_active || owner.prompt.empty() || owner.history.size() + 1 != owner.prompt.size() ||
                owner.prefill_pos + 1 != owner.prompt.size()) return refuse("adapter: final prompt row state");
            const uint32_t pos = (uint32_t) owner.history.size();
            if (pool_.cells(owner.handle) != pos)
                return refuse("adapter: final prompt row page ledger", ledger_detail(slot, pos));
            ends[slot] = pos + 1;
            needed[slot] = true;
            rows.push_back(sampled::PromptTailRow{slot, owner.prompt.back(), (int64_t) pos});
        }
        if (rows.empty()) { ready = true; return true; }
        if (!reserve_pages(ends, needed)) return false;
        std::vector<std::pair<unsigned, uint32_t>> grew;
        if (!commit_reserved_maps(ends, needed, grew)) return false;
        auto pending_grew = grew;
        auto forget_committed = [&](unsigned slot) {
            pending_grew.erase(std::remove_if(pending_grew.begin(), pending_grew.end(),
                                              [slot](const auto& item) { return item.first == slot; }),
                                pending_grew.end());
        };
        const bool rows_ok = sampled::run_prompt_tail_rows_serial(rows.data(), rows.size(), [&](const auto& row) {
            const int slot = (int) row.slot;
            set_sampling(row.slot, true);
            int32_t target = -1;
            if (!run_rows_(&slot, 1, &row.token, &row.position, &target, err_)) {
                refuse("adapter: target prompt row refused", ledger_report(pending_grew));
                restore_ledgers(pending_grew);
                return false;
            }
            note_verifier_rows(&slot, 1);
            keep_.assign(owners_.size(), 0);
            keep_[row.slot] = 1;
            if (target < 0 || target >= vocab_ || !save_residual(row.slot, verifier_.final_R_all(), 0)) {
                refuse("adapter: target prompt row output or residual", ledger_report(pending_grew));
                restore_ledgers(pending_grew);
                return false;
            }
            if (!verifier_.commit_slot_prefixes(keep_.data(), err_)) {
                refuse("adapter: prompt row commit refused", ledger_report(pending_grew));
                restore_ledgers(pending_grew);
                return false;
            }
            auto& owner = owners_[row.slot];
            owner.history.push_back(row.token);
            owner.next = target;
            owner.next_ready = true;
            owner.prefill_pos = owner.prompt_count;
            // Once the one-row prefix is fenced, it must not be rolled back with later owners' uncommitted rows.
            forget_committed(row.slot);
            if (pool_.cells(owner.handle) != owner.history.size()) {
                refuse("adapter: prompt row ledger after the verifier commit",
                       ledger_detail(row.slot, (uint32_t) owner.history.size()));
                restore_ledgers(pending_grew);
                return false;
            }
            return true;
        });
        if (!rows_ok) return false;
        if (!pending_grew.empty())
            return refuse("adapter: prompt row ledger retained an uncommitted map", ledger_report(pending_grew));
        for (const auto& row : rows) {
            auto& owner = owners_[row.slot];
            const int32_t token = owner.next;
            if (!launch_one_chain(row.slot, 1, &token, row.position, 0, last_R_[row.slot])) return false;
        }
        ready = true;
        return true;
    }
    bool drop_owner(unsigned slot) {
        auto& owner = owners_[slot];
        if (!pool_.valid(owner.handle)) return refuse("adapter: owner handle is not valid");
        if (!reset_mtp(slot)) four::failstop("sampled-MTP owner draft reset failed");
        Pool::Ticket ticket;
        if (!pool_.release(owner.handle, ticket)) return refuse("adapter: owner page release refused");
        four::MapTransaction tx(pool_, ticket);
        clear_full_map(slot, tx);
        tx.finish();
        owner.handle = {};
        owner.generation = 0;
        owner.history.clear();
        clear_owner_run(owner);
        return true;
    }

public:
    Adapter(Pool& pool, const std::array<SessionState*, Pool::slot_count>& views,
            const std::array<Prefill*, Pool::slot_count>& prefill,
            Verifier& verifier, const std::array<MtpDrafter*, Pool::slot_count>& mtp,
            const std::array<float*, Pool::slot_count>& last_R,
            const strata::core::ModelGeometry& draft_geometry, Reset reset, Memory memory, RunRows run_rows,
            int64_t prefill_chunk, uint32_t capacity, int64_t vocab, int64_t hcn,
            std::vector<int32_t> map = {})
        : pool_(pool), views_(views), prefill_(prefill), mtp_(mtp), last_R_(last_R), verifier_(verifier),
          draft_geometry_(draft_geometry), reset_(std::move(reset)), memory_(std::move(memory)),
          run_rows_(std::move(run_rows)), map_(std::move(map)), hcn_(hcn), vocab_(vocab),
          capacity_(capacity), prefill_chunk_(prefill_chunk) {
        if (capacity_ != Pool::conversation_cells || capacity_ == 0 || vocab_ <= 0 || hcn_ <= 0 ||
            prefill_chunk_ <= 0 || map_.size() != pages(Pool::conversation_cells) ||
            std::any_of(views_.begin(), views_.end(), [](auto* s) { return s == nullptr; }) ||
            std::any_of(prefill_.begin(), prefill_.end(), [](auto* p) { return p == nullptr; }) ||
            std::any_of(mtp_.begin(), mtp_.end(), [](auto* m) { return m == nullptr; }) ||
            std::any_of(last_R_.begin(), last_R_.end(), [](auto* r) { return r == nullptr; }) || !reset_ || !memory_ || !run_rows_)
            throw std::invalid_argument("incompatible sampled-MTP serving adapter");
        wave_witness_ = wave_witness_requested();
        tokens_.reserve(2 * Pool::slot_count);
        positions_.reserve(2 * Pool::slot_count);
        slots_.reserve(2 * Pool::slot_count);
        targets_.reserve(2 * Pool::slot_count);
        keep_.assign(Pool::slot_count, 0);
        mtp_next_.reserve((size_t) prefill_chunk_);
        for (unsigned slot = 0; slot < prefill_.size(); ++slot) {
            owners_[slot].history.reserve(capacity_);
            owners_[slot].prompt.reserve(capacity_);
            prefill_[slot]->on_chunk = [this, slot](const float* rows, int64_t count, int64_t pos0, std::string& err) {
                return on_prompt_chunk(slot, rows, count, pos0, err);
            };
        }
    }
    Adapter(const Adapter&) = delete;
    Adapter& operator=(const Adapter&) = delete;
    ~Adapter() {
        for (auto* pf : prefill_) if (pf) pf->on_chunk = {};
    }

    // What stopped the last transaction: the boundary this adapter refused at, and, when the step kept one, its own
    // words.  Neither is printed here; the serving caller reads both and prints them beside the protocol boundary.
    const char* refusal() const { return refusal_; }
    const std::string& refusal_detail() const { return detail_; }
    const std::string& reason() const { return err_; }

    bool create(uint32_t slot, uint64_t& generation) {
        begin_step();
        generation = 0;
        if (batch_active_ || slot >= owners_.size() || pool_.valid(owners_[slot].handle) ||
            !check_memory("before sampled-MTP create", 0)) return refuse("adapter: create state, slot, or admission");
        if (!reset_mtp(slot)) four::failstop("sampled-MTP create reset failed");
        Pool::Ticket ticket;
        Pool::Handle handle;
        if (!pool_.acquire(slot, 0, ticket, handle)) return false;
        four::MapTransaction tx(pool_, ticket);
        clear_full_map(slot, tx);
        tx.finish();
        auto& owner = owners_[slot];
        owner.handle = handle;
        owner.generation = handle.generation;
        owner.history.clear();
        clear_owner_run(owner);
        generation = handle.generation;
        return true;
    }

    bool drop(uint32_t slot, uint64_t generation) {
        begin_step();
        if (batch_active_ || slot >= owners_.size() || !live(slot, generation) ||
            !check_memory("before sampled-MTP drop", 0)) return refuse("adapter: drop state, lease, or admission");
        return drop_owner(slot);
    }

    bool preflight_batch(const std::vector<Request>& requests, uint32_t capacity, int64_t vocab,
                         Error& error, std::array<uint32_t, Pool::slot_count>& reused_by_slot) {
        begin_step();
        error = Error::invalid_request;
        reused_by_slot.fill(0);
        if (batch_active_ || pool_.poisoned() || requests.empty() || requests.size() > Pool::slot_count ||
            capacity != capacity_ || vocab != vocab_ || !check_memory("sampled-MTP batch preflight", 0)) {
            error = Error::capacity;
            return refuse("adapter: batch preflight handshake or admission");
        }
        struct Candidate {
            const Request* request = nullptr;
            std::vector<int32_t> prompt;
            uint32_t reused = 0;
        };
        std::array<Candidate, Pool::slot_count> candidates{};
        std::array<bool, Pool::slot_count> seen{};
        uint64_t extra_pages = 0;
        for (const auto& request : requests) {
            const unsigned slot = request.slot;
            if (slot >= owners_.size() || seen[slot] || !live(slot, request.generation)) {
                error = slot < owners_.size() && owners_[slot].generation != request.generation ? Error::stale : Error::invalid_request;
                return false;
            }
            seen[slot] = true;
            auto& owner = owners_[slot];
            if (owner.run_active || pool_.cells(owner.handle) != owner.history.size()) {
                return refuse("adapter: owner history and page ledger disagree at batch preflight",
                              ledger_detail(slot, (uint32_t) owner.history.size()));
            }
            Candidate& candidate = candidates[slot];
            candidate.request = &request;
            std::string_view csv = request.prompt_csv;
            while (!csv.empty()) {
                const size_t comma = csv.find(',');
                int64_t token = -1;
                if (!four::number(csv.substr(0, comma), token) || token < 0 || token >= vocab_ ||
                    candidate.prompt.size() >= capacity_) {
                    error = candidate.prompt.size() >= capacity_ ? Error::capacity : Error::invalid_request;
                    return false;
                }
                candidate.prompt.push_back((int32_t) token);
                if (comma == std::string_view::npos) break;
                csv.remove_prefix(comma + 1);
                if (csv.empty()) { error = Error::invalid_request; return false; }
            }
            if (candidate.prompt.empty() || candidate.prompt.size() != request.prompt_tokens || !request.max_new ||
                request.max_new > capacity_ - candidate.prompt.size()) {
                error = request.max_new > capacity_ - std::min<uint32_t>(capacity_, (uint32_t) candidate.prompt.size())
                            ? Error::capacity : Error::invalid_request;
                return false;
            }
            if (owner.history.size() > candidate.prompt.size() ||
                !std::equal(owner.history.begin(), owner.history.end(), candidate.prompt.begin())) {
                error = Error::prefix;
                return false;
            }
            candidate.reused = (uint32_t) owner.history.size();
            reused_by_slot[slot] = candidate.reused;
            const uint32_t wanted = pages((uint32_t) candidate.prompt.size() + request.max_new);
            const uint32_t have = pool_.committed_pages(owner.handle);
            if (wanted > have) extra_pages += wanted - have;
        }
        if (extra_pages > pool_.free_pages()) {
            error = Error::capacity;
            return refuse("adapter: batch preflight page budget");
        }
        // All members and the aggregate physical page budget are proven before any MTP state changes.
        for (unsigned slot = 0; slot < candidates.size(); ++slot) {
            auto& candidate = candidates[slot];
            if (!candidate.request) continue;
            auto& owner = owners_[slot];
            mtp_[slot]->set_prompt_len((int64_t) candidate.prompt.size());
            if (candidate.reused && candidate.prompt.size() > candidate.reused) {
                if (!owner.last_residual_valid) four::failstop("sampled-MTP continuation has no retained target residual");
                const int32_t next_prompt_token = candidate.prompt[candidate.reused];
                if (!mtp_[slot]->prefill(last_R_[slot], &next_prompt_token, 1, (int64_t) candidate.reused - 1, err_, true))
                    four::failstop("sampled-MTP continuation state repair failed");
            }
            owner.prompt = std::move(candidate.prompt);
            owner.prompt_count = (uint32_t) owner.prompt.size();
            owner.max_new = candidate.request->max_new;
            owner.produced = 0;
            owner.reused = candidate.reused;
            owner.sampling = candidate.request->sampling;
            owner.sampling.logit_bias = nullptr;
            owner.prefill_pos = candidate.reused;
            owner.reply_start = strata::kernels::penalty_counts_prompt(std::getenv("STRATA_PENALTY_PROMPT"))
                                    ? 0u : owner.prompt_count;
            owner.run_active = true;
            owner.next_ready = candidate.reused == owner.prompt_count && owner.next_ready;
            if (!owner.next_ready) {
                owner.has_draft = false;
                owner.next = -1;
            }
            mtp_[slot]->set_prompt_len(owner.prompt_count);
            if (wave_witness_)
                std::fprintf(stderr, "strata: sampled-MTP owner sampling: slot=%u generation=%llu temperature=%.6f "
                                     "greedy=%d top_k=%d top_p=%.6f min_p=%.6f min_keep=%d penalty_last_n=%d "
                                     "penalty_repeat=%.6f seed=%llu prompt_tokens=%u reply_start=%u\n",
                             slot, (unsigned long long) owner.generation, (double) owner.sampling.temperature,
                             owner.sampling.greedy ? 1 : 0, owner.sampling.top_k, (double) owner.sampling.top_p,
                             (double) owner.sampling.min_p, owner.sampling.min_keep, owner.sampling.penalty_last_n,
                             (double) owner.sampling.penalty_repeat, (unsigned long long) owner.sampling.seed,
                             owner.prompt_count, owner.reply_start);
        }
        batch_active_ = true;
        error = Error::invalid_request;
        return true;
    }

    bool prefill_batch_unit(bool& all_prompts_ready) {
        begin_step();
        all_prompts_ready = false;
        if (!batch_active_ || pool_.poisoned() || !check_memory("before sampled-MTP prefill", 0))
            return refuse("adapter: prefill unit state or admission");
        std::array<uint32_t, Pool::slot_count> ends{};
        std::array<bool, Pool::slot_count> needed{};
        for (unsigned slot = 0; slot < owners_.size(); ++slot) {
            auto& owner = owners_[slot];
            if (!owner.run_active || owner.next_ready || owner.prefill_pos >= owner.prompt_count - 1) continue;
            const uint32_t count = (uint32_t) std::min<int64_t>(prefill_chunk_,
                (int64_t) owner.prompt_count - 1 - owner.prefill_pos);
            ends[slot] = owner.prefill_pos + count;
            needed[slot] = true;
        }
        bool any_prefill = false;
        for (bool value : needed) any_prefill = any_prefill || value;
        if (any_prefill) {
            if (!reserve_pages(ends, needed)) return false;
            for (unsigned slot = 0; slot < owners_.size(); ++slot) {
                if (!needed[slot]) continue;
                auto& owner = owners_[slot];
                const uint32_t begin = owner.prefill_pos;
                const uint32_t count = ends[slot] - begin;
                // The pool publishes an owner's cells when its map transaction fences, so before this owner's chunk
                // runs the ledger must still be the cells the prompt has already written.  A ledger ahead of the
                // cursor means cells were committed that no row wrote; a cursor ahead of the ledger means a chunk ran
                // against pages the ledger never gave it.
                if (pool_.cells(owner.handle) != begin)
                    return refuse("adapter: prompt page ledger disagrees with the prefill position",
                                  ledger_detail(slot, begin));
                if (owner.history.size() != begin)
                    return refuse("adapter: prompt history disagrees with the prefill cursor",
                                  ledger_detail(slot, begin));
                std::vector<int64_t> ids(count);
                for (uint32_t i = 0; i < count; ++i) ids[i] = owner.prompt[(size_t) begin + i];
                // One owner's chunk, in the order the qualified serial serving path uses: reserve the pages, publish
                // their map, run the rows on that map, then fence.  Only the fence moves the ledger, and the prompt
                // cursor and the written history advance with it, so the ledger never claims a cell no row wrote.
                Pool::Ticket ticket;
                if (!pool_.grow(owner.handle, ends[slot], ticket))
                    four::failstop("sampled-MTP aggregate page preflight diverged");
                four::MapTransaction tx(pool_, ticket);
                tx.install(*views_[slot], pages(begin), map_);
                if (!prefill_[slot]->run(ids.data(), count, begin, err_))
                    tx.fail((std::string("adapter: prompt prefill refused: ") + err_ + " | " +
                             ledger_detail(slot, begin)).c_str());
                tx.finish();
                owner.history.insert(owner.history.end(), owner.prompt.begin() + begin, owner.prompt.begin() + ends[slot]);
                owner.prefill_pos = ends[slot];
            }
            if (!check_memory("after sampled-MTP prompt unit", 0)) return refuse("adapter: memory after the prompt unit");
            return true;
        }
        std::array<bool, Pool::slot_count> needs_final{};
        bool any_final = false;
        for (unsigned slot = 0; slot < owners_.size(); ++slot) {
            auto& owner = owners_[slot];
            if (!owner.run_active) continue;
            if (owner.next_ready && owner.history.size() == owner.prompt_count) continue;
            if (owner.history.size() + 1 != owner.prompt_count || owner.prefill_pos + 1 != owner.prompt_count)
                return refuse("adapter: prompt tail is not one unfilled cell from the accepted prompt");
            needs_final[slot] = true;
            any_final = true;
        }
        if (any_final) {
            if (!final_prompt_rows(needs_final, all_prompts_ready)) return false;
            if (!check_memory("after sampled-MTP prompt final rows", 0)) return false;
            return true;
        }
        all_prompts_ready = true;
        return true;
    }

    bool decode_batch_wave(std::vector<WaveOutput>& output) {
        begin_step();
        output.clear();
        if (!batch_active_ || pool_.poisoned() || !check_memory("sampled-MTP decode boundary", 0))
            return refuse("adapter: decode boundary state or admission");
        std::vector<sampled::OwnerInput> inputs;
        inputs.reserve(Pool::slot_count);
        for (unsigned slot = 0; slot < owners_.size(); ++slot) {
            const auto& owner = owners_[slot];
            if (!owner.run_active) continue;
            if (!owner.next_ready || owner.history.size() != pool_.cells(owner.handle) || owner.next < 0 ||
                owner.next >= vocab_ || owner.produced >= owner.max_new)
                return refuse("adapter: owner is not ready at the decode boundary",
                              ledger_detail(slot, (uint32_t) owner.history.size()));
            sampled::OwnerInput item;
            item.slot = slot;
            item.generation = owner.generation;
            item.position = (int64_t) owner.history.size();
            item.current = owner.next;
            item.draft = owner.draft;
            item.remaining = owner.max_new - owner.produced;
            item.seed = owner.sampling.seed;
            item.has_draft = owner.has_draft;
            inputs.push_back(item);
        }
        if (inputs.empty()) return refuse("adapter: no owner is active for this wave");
        const int32_t* eos = nullptr;
        size_t eos_count = 0;
        std::array<int32_t, 2> eos_storage{};
        // The caller supplies stop-token policy by limiting this list in set_eos_ids().
        eos = eos_ids_.data(); eos_count = eos_count_;
        (void) eos_storage;
        sampled::Plan plan;
        sampled::Error plan_error = sampled::Error::none;
        if (!sampled::make_plan(inputs.data(), inputs.size(), vocab_, (size_t) kWaveRows,
                                eos, eos_count, plan, plan_error)) return refuse("adapter: wave plan refused");
        // The window is built once, at start-up; the wave is made here, every step.  If they disagree, say so with the
        // counts before asking the verifier for rows it cannot hold.
        if ((int) plan.rows.size() > window_row_capacity())
            return refuse("adapter: wave rows exceed the batch window", rows_detail(plan));
        slots_.clear(); tokens_.clear(); positions_.clear();
        slots_.reserve(plan.rows.size()); tokens_.reserve(plan.rows.size()); positions_.reserve(plan.rows.size());
        std::array<uint32_t, Pool::slot_count> ends{};
        std::array<bool, Pool::slot_count> needed{};
        for (const auto& row : plan.rows) {
            slots_.push_back((int) row.slot);
            tokens_.push_back(row.token);
            positions_.push_back(row.position);
            ends[row.slot] = (uint32_t) row.position + 1;
            needed[row.slot] = true;
        }
        for (const auto& group : plan.groups) ends[group.slot] = (uint32_t) group.position + group.count;
        if (!reserve_pages(ends, needed)) return false;
        std::vector<std::pair<unsigned, uint32_t>> grew;
        if (!commit_reserved_maps(ends, needed, grew)) return false;
        for (unsigned slot = 0; slot < owners_.size(); ++slot)
            if (owners_[slot].run_active) set_sampling(slot);
        targets_.assign(plan.rows.size(), -1);
        if (!run_rows_(slots_.data(), (int) slots_.size(), tokens_.data(), positions_.data(), targets_.data(), err_)) {
            refuse("adapter: verifier rows refused",
                   rows_detail(plan) + " | " + ledger_report(grew));
            restore_ledgers(grew);
            return false;
        }
        note_verifier_rows(slots_.data(), (int) slots_.size());
        std::vector<sampled::Result> results;
        sampled::Error resolve_error = sampled::Error::none;
        if (!sampled::resolve(plan, targets_.data(), targets_.size(), vocab_, eos, eos_count, results, resolve_error) ||
            results.size() != plan.groups.size()) {
            refuse("adapter: sampled resolution refused", ledger_report(grew));
            restore_ledgers(grew);
            return false;
        }
        output.reserve(results.size());
        for (const auto& result : results) {
            const auto& owner = owners_[result.slot];
            WaveOutput wave;
            if (!wire::to_wave_output(result, owner.prompt_count, owner.reused, owner.produced, vocab_, wave)) {
                refuse("adapter: wave output rejected", ledger_report(grew));
                restore_ledgers(grew);
                return false;
            }
            output.push_back(std::move(wave));
        }
        keep_.assign(owners_.size(), 0);
        for (const auto& result : results) keep_[result.slot] = (int) result.accepted_rows;
        if (!verifier_.commit_slot_prefixes(keep_.data(), err_)) {
            refuse("adapter: verifier commit refused", ledger_report(grew));
            restore_ledgers(grew);
            return false;
        }
        for (size_t i = 0; i < results.size(); ++i) {
            const auto& group = plan.groups[i];
            const auto& result = results[i];
            // The reading this lane is judged against asks one question per position: did the wave emit the target
            // row's own sample, or the draft it was compared with.  Both numbers are named here, at the position
            // the wave ran, with the sampling that owner's state carries.
            if (wave_witness_ && wave_witness_lines_ < kWaveWitnessCap) {
                ++wave_witness_lines_;
                std::fprintf(stderr, "strata: sampled-MTP wave: slot=%u generation=%llu position=%lld rows=%u "
                                     "current=%d draft=%d target_first=%d target_last=%d accepted=%d emitted=%u "
                                     "next=%d temperature=%.6f greedy=%d penalty_last_n=%d seed=%llu\n",
                             result.slot, (unsigned long long) result.generation, (long long) group.position,
                             group.count, group.current, group.draft, targets_[(size_t) group.first],
                             targets_[(size_t) group.first + result.accepted_rows - 1],
                             result.accepted_draft ? 1 : 0, result.emitted_count, result.next,
                             (double) owners_[result.slot].sampling.temperature,
                             owners_[result.slot].sampling.greedy ? 1 : 0,
                             owners_[result.slot].sampling.penalty_last_n,
                             (unsigned long long) owners_[result.slot].sampling.seed);
            }
            if (group.count == 2 && last_multi_owner_slots_[result.slot]) {
                ++multi_owner_draft_attempts_;
                ++multi_owner_draft_attempts_by_slot_[result.slot];
                if (result.accepted_draft) ++multi_owner_drafts_accepted_;
                else ++multi_owner_drafts_rejected_;
            }
            auto& owner = owners_[result.slot];
            const uint32_t accepted_last_row = (uint32_t) group.first + result.accepted_rows - 1;
            const uint32_t committed = (uint32_t) (group.position + result.accepted_rows);
            if (!save_residual(result.slot, verifier_.final_R_all(), accepted_last_row))
                return refuse("adapter: wave residual after the verifier commit", ledger_detail(result.slot, committed));
            if (!contract_map(result.slot, committed))
                return refuse("adapter: page contraction after the wave refused", suffix_detail(result.slot, committed));
            for (uint32_t j = 0; j < result.emitted_count; ++j) owner.history.push_back(result.emitted[j]);
            owner.next = result.next;
            owner.next_ready = true;
            owner.produced += result.emitted_count;
            owner.has_draft = false;
            owner.draft = -1;
            if (owner.history.size() != committed || pool_.cells(owner.handle) != committed)
                return refuse("adapter: owner ledger after the wave", ledger_detail(result.slot, committed));
            if (!result.done) {
                const float* residual = verifier_.final_R_all() + group.first * (size_t) hcn_;
                if (!launch_one_chain(result.slot, (int) result.accepted_rows, targets_.data() + group.first,
                                      group.position, (int) result.accepted_rows - 1, residual))
                    return refuse("adapter: drafter chain after the wave refused");
            }
        }
        return check_memory("after sampled-MTP wave", 0) ? true : refuse("adapter: memory after the wave");
    }

    bool finish_run(uint32_t slot, uint64_t generation, uint32_t occupied) {
        begin_step();
        if (!batch_active_ || !live(slot, generation)) return refuse("adapter: completion lease");
        auto& owner = owners_[slot];
        if (!owner.run_active || !owner.next_ready || owner.history.size() != occupied ||
            pool_.cells(owner.handle) != occupied || owner.produced > owner.max_new)
            return refuse("adapter: completion ledger", ledger_detail(slot, occupied));
        owner.run_active = false;
        return true;
    }
    bool cancel_generation(uint32_t slot, uint64_t generation) {
        begin_step();
        if (!batch_active_ || !live(slot, generation) || !owners_[slot].run_active)
            return refuse("adapter: cancellation lease");
        return drop_owner(slot);
    }
    bool finish_batch() {
        begin_step();
        if (!batch_active_) return refuse("adapter: no batch to finish");
        for (const auto& owner : owners_) if (owner.run_active) return refuse("adapter: an owner is still running");
        if (cudaDeviceSynchronize() != cudaSuccess || !check_memory("after sampled-MTP batch", 0))
            return refuse("adapter: batch completion fence");
        batch_active_ = false;
        return true;
    }
    bool shutdown_fence() {
        begin_step();
        for (unsigned slot = 0; slot < owners_.size(); ++slot) {
            if (!pool_.valid(owners_[slot].handle)) continue;
            if (!drop_owner(slot)) return false;
        }
        batch_active_ = false;
        if (cudaDeviceSynchronize() != cudaSuccess || !check_memory("sampled-MTP shutdown fence", 0))
            return refuse("adapter: shutdown fence");
        if (!witness_printed_) {
            std::fprintf(stderr, "strata: sampled-MTP batch witness: verifier_calls=%llu multi_owner_calls=%llu "
                                 "multi_owner_rows=%llu max_rows=%llu completed_mtp_chains=%llu "
                                 "multi_owner_mtp_by_slot=%llu,%llu,%llu,%llu "
                                 "multi_owner_draft_attempts=%llu accepted=%llu rejected=%llu "
                                 "draft_attempts_by_slot=%llu,%llu,%llu,%llu checkpoint_mode=disabled\n",
                         (unsigned long long) verifier_calls_, (unsigned long long) multi_owner_verifier_calls_,
                         (unsigned long long) multi_owner_verifier_rows_, (unsigned long long) max_verifier_rows_,
                         (unsigned long long) mtp_chain_calls_,
                         (unsigned long long) multi_owner_mtp_by_slot_[0],
                         (unsigned long long) multi_owner_mtp_by_slot_[1],
                         (unsigned long long) multi_owner_mtp_by_slot_[2],
                         (unsigned long long) multi_owner_mtp_by_slot_[3],
                         (unsigned long long) multi_owner_draft_attempts_,
                         (unsigned long long) multi_owner_drafts_accepted_,
                         (unsigned long long) multi_owner_drafts_rejected_,
                         (unsigned long long) multi_owner_draft_attempts_by_slot_[0],
                         (unsigned long long) multi_owner_draft_attempts_by_slot_[1],
                         (unsigned long long) multi_owner_draft_attempts_by_slot_[2],
                         (unsigned long long) multi_owner_draft_attempts_by_slot_[3]);
            std::fflush(stderr);
            witness_printed_ = true;
        }
        if (wave_witness_)
            std::fprintf(stderr, "strata: sampled-MTP wave witness lines=%llu cap=%llu\n",
                         (unsigned long long) wave_witness_lines_, (unsigned long long) kWaveWitnessCap);
        return true;
    }
    void set_eos_ids(const int32_t* ids, size_t count) {
        if (count && ids) eos_ids_.assign(ids, ids + count);
        else eos_ids_.clear();
        eos_count_ = eos_ids_.size();
    }

private:
    std::vector<int32_t> eos_ids_;
    size_t eos_count_ = 0;
};

} // namespace strata::program::orin_shared_mtp_cuda
