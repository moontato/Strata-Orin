// Serialized execution adapter; the caller owns model and CUDA resources.
#pragma once

#include "strata/core/logit_bias.hpp"
#include "strata/program/orin_four_slot_cuda.hpp"
#include "strata/program/orin_shared_serve.hpp"
#include "strata/program/orin_shared_serve_checkpoints.hpp"
#include "strata/program/orin_shared_serve_window.hpp"
#include "strata/program/orin_shared_vision.hpp"
#ifdef STRATA_ORIN_CANONICAL_BOUNDARY_EXPERIMENT
#include "strata/program/orin_canonical_boundary_experiment.hpp"
#endif
#include <algorithm>
#include <array>
#include <cstdint>
#include <cstdio>
#include <functional>
#include <fstream>
#include <memory>
#include <limits>
#include <new>
#include <optional>
#include <stdexcept>
#include <string>
#include <type_traits>
#include <string_view>
#include <utility>
#include <vector>

namespace strata::program::orin_shared_serve_cuda {
using orin_four_slot::MapTransaction;
using orin_four_slot::Pool;
using orin_four_slot::SessionState;
using orin_shared_serve::Error;
using orin_shared_serve::greedy_serving_sampling;
using orin_shared_serve::ServingCheckpointConfig;
using orin_shared_serve::ServingCheckpointManager;
using orin_shared_serve::ServingCheckpointRecord;
using orin_shared_serve::ServingCheckpointSave;
using orin_shared_serve::ServingCheckpointSelection;

// reset(slot, session) resets private model state; this adapter clears the map.
// prefill(slot, session, tokens, count, absolute_pos) executes one prompt chunk.
// step(slot, session, token, absolute_pos, next_out) executes and commits the
// model's one-token verifier window. The adapter fences both callbacks before
// publishing ledger/history; next_out is the next choice this lease's own sampling made - greedy for every lease
// that named none, and greedy for every run before the S_CFG frame existed. memory(label) checks headroom; witness
// reports a fenced
// growth after publication (never use it to dispatch work or produce wire output).
//
// Pictures are the caller's resources too: PicturePaths names the directory the engine reads <id>.sve1 from and the
// model's embedding width those rows must match.  An empty directory keeps the lane text-only: no S_IMG frame is
// ever accepted, no device buffer is allocated, and every frame of every run is the one it was before pictures.
// What one unit of a picture run needs from the model code: the rows to embed in place of the placeholder cells,
// and this owner's (t, h, w) table for the cells of the run.  The adapter fills it before it calls the prefill or
// step callback and clears it after, so a callback's signature - and every caller that does not use pictures - is
// exactly what it was.  These two types live outside the template so a caller can name them without naming the
// adapter's template arguments.
using ServingPictureHandoff = orin_shared_vision::Handoff;

// Where the engine reads the picture rows a lease names: <dir>/<id>.sve1, each one the post-projection rows of one
// picture, n_embd wide.  An empty dir means this engine takes no picture: S_IMG is refused, no picture buffer is
// ever allocated, and the lane runs exactly as it did before pictures existed.
struct ServingPicturePaths {
    std::string dir;
    int32_t n_embd = 0;
    ServingPictureHandoff* handoff = nullptr;   // filled for the units of a picture run; null: nothing is handed over
};

// All hooks are opt-in. The model side owns and synchronizes its drafter and verifier objects.
// prefill_chunk is called immediately before trunk prefill, while the picture hand-off is installed; it receives
// the following prompt IDs and installs the model-side chunk callback that consumes the residual rows during the
// prefill. The model-side prefill callback clears that chunk callback after its run. single_step is called immediately after
// the target's self-committed T=1 step, and must retain its residual and catch up draft state as needed, including
// discarding/overwriting proposals that were not used when sampled q was unavailable. slot_ready
// is true only when both the residual and the owner's draft prefix are usable. reset_slot must fence draft work.
// verify_window must leave its T>=2 target rows uncommitted and retain their inputs, outputs and residuals until
// commit_window. commit_window must commit exactly n_keep, update the committed reply/penalty history and draft
// state, and retain the last committed residual. If launch_next_draft is true it may return cached proposals; for a
// sampled window it may do so only with valid q rows in the same probability mode, otherwise it returns zero.
// read_row_logprob scores the token chosen by that verifier row using pre-bias logits, before commit_window.
// Callbacks returning false after device work are engine failures, not ordinary capacity refusals.
struct MtpHooks {
    std::function<bool(uint32_t, uint32_t, uint32_t, bool)> begin_run; // prompt cells, reused cells, enabled
    std::function<bool(uint32_t)> reset_slot;
    std::function<bool(uint32_t)> slot_ready;
    std::function<bool(uint32_t, const int64_t*, uint32_t, uint32_t)> prefill_chunk;
    std::function<bool(uint32_t, int64_t, uint32_t, int64_t)> single_step;
    std::function<bool(uint32_t, int64_t, uint32_t)> repair_continuation;
    std::function<bool(uint32_t, int64_t, uint32_t, bool, bool, int, int32_t*, int&, bool&)> draft_step;
    std::function<bool(uint32_t, SessionState&, const int64_t*, int, uint32_t, int64_t*, bool)> verify_window;
    std::function<bool(uint32_t, int, bool, int32_t*, int&)> commit_window;
    std::function<bool(uint32_t, int, int64_t, int, std::string&)> read_row_logprob;
    std::function<bool(uint32_t, std::vector<float>&)> save_checkpoint_residual;
    std::function<bool(uint32_t, const std::vector<float>&)> restore_checkpoint_residual;
    // Prices the complete checkpoint, including extra bytes, in the model's checkpoint-reserve policy and must
    // initialize the bookkeeping consumed by the normal checkpoint-save callback. A separate room check for only
    // the extra bytes is not enough; Commit 1B must extend the original combined-price path.
    std::function<bool(uint32_t, const SessionState&, uint32_t, uint64_t)> admit_checkpoint;
    uint64_t checkpoint_residual_bytes = 0;
};

template<class Reset, class Prefill, class Step, class Memory, class Witness>
class Adapter {
  public:
    using PictureHandoff = ServingPictureHandoff;   // the model side's view of the unit's pictures
    using PicturePaths = ServingPicturePaths;       // the directory the rows come from, and the hand-off it fills

  private:
    struct Owner {
        Pool::Handle handle;
        std::vector<int64_t> history;
        int64_t next = -1;
        // What this lease's next run draws with.  Greedy until the lease names otherwise (S_CFG), and back to greedy
        // when that run ends - see greedy_serving_sampling() in orin_shared_serve.hpp.
        strata::kernels::SamplerParams sampling = greedy_serving_sampling();
        bool sampling_named = false;
        std::vector<float> logit_bias;
        bool next_biased = false;
        bool next_sampled = false;
        int logprobs_k = -1;
        std::string next_lp;
        std::string emitted_lp;
        bool mtp_ready = false;
        std::array<int32_t, 3> mtp_drafts{};
        int mtp_draft_count = 0;
        bool mtp_drafts_spec_q = false;
    };
    // The pictures one lease names for its next run: the grids from the wire, the rows read from the engine's
    // picture directory, and one identity per picture.
    struct Attached {
        std::vector<orin_shared_vision::ImageSource> sources;
        std::vector<orin_shared_vision::ImageRecord> records;
        std::vector<float> embeddings;
        std::vector<uint64_t> keys;
        bool attached = false;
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
    // The model side's sampling hook: install this slot's sampler parameters (and whatever penalty history it needs
    // with them) before the run's first step.  Empty by default: an engine that never installs one has no sampling
    // path and refuses S_CFG, exactly as it did before this frame existed.
    // A frame names the parameters (run_prompt_cells 0: no run is admitted yet, the model side validates and
    // remembers them); a run's admission installs them for that lease, and run_prompt_cells is that run's prompt
    // cells - the cell its reply begins at, which is what a penalty window counts from.
    using Configure = std::function<bool(uint32_t slot, uint64_t generation, uint32_t run_prompt_cells,
                                         int64_t last_prompt_token, const strata::kernels::SamplerParams&,
                                         const std::vector<float>&)>;
    using LogprobReader = std::function<bool(uint32_t, int64_t, int, std::string&)>;
    Pool& pool_;
    const std::array<SessionState*, Pool::slot_count> views_;
    Reset reset_;
    Prefill prefill_;
    Step step_;
    Memory memory_;
    Witness witness_;
    std::vector<int32_t> staging_;
    PicturePaths pictures_;
    std::array<Attached, Pool::slot_count> attached_{};
    std::array<orin_shared_vision::Ledger, Pool::slot_count> committed_{};   // pictures each lease's cells hold
    orin_shared_vision::Plan plan_{};                                        // this run's plan
    // One unit's picture hand-off: host rows indexed by cell (null where the cell is text) and the owner's host
    // (t, h, w) table.  The adapter never uploads them itself; the native callback copies them into the device
    // staging it already owns, exactly as the reference vision request does.
    std::vector<const float*> picture_rows_host_;   // one entry per prompt cell: the picture row, or null
    uint32_t picture_row_count_ = 0;
    std::array<Owner, Pool::slot_count> owners_{};
    std::vector<int64_t> prompt_;
    Pool::Handle run_{};
    RunCheckpoint run_checkpoint_{};
    uint32_t limit_ = 0;
    uint32_t reused_cells_ = 0;
    // This run's chat-turn boundary: the last cell in the prompt that opens a chat turn, strictly past the cells
    // the run reuses (-1 when the chain takes no turn boundary or the prompt names none).  prefill_unit stops a
    // chunk there and save_turn_checkpoint takes the chain's record there.  -1 until preflight has read a prompt.
    int64_t turn_at_ = -1;
    int64_t vocab_ = 0;
    std::optional<ServingCheckpointManager> checkpoints_;
    CheckpointAdmission admit_checkpoint_;
    CheckpointSave save_checkpoint_;
    CheckpointRestore restore_checkpoint_;
    Configure configure_;
    LogprobReader logprob_reader_;
    std::optional<MtpHooks> mtp_;
    int mtp_width_ = 0;
    orin_shared_serve::MtpPendingWindow mtp_pending_;
    bool mtp_run_disabled_ = false, mtp_repaired_ = false, mtp_pending_spec_q_ = false;
    uint64_t mtp_windows_ = 0, mtp_proposed_ = 0, mtp_accepted_ = 0, mtp_fallback_ = 0;
    static constexpr uint32_t chunk_ = 1024;
    // Put this run's pictures in front of the callback that is about to run a unit of them, then take them back.
    // A run with no picture hands over nothing, and a caller that asked for no handoff notices nothing: every
    // text-only call stays exactly the call it has always been.
    bool offer_pictures() {
        if (!pictures_.handoff) return !plan_.active();
        if (!plan_.active()) { *pictures_.handoff = PictureHandoff{}; return true; }
        if (!prepare_picture_rows()) return false;
        *pictures_.handoff = PictureHandoff{picture_rows_host_.data(), picture_row_count_,
                                            plan_.table.data(), (uint32_t) (plan_.table.size() / 3)};
        return true;
    }
    void withdraw_pictures() { if (pictures_.handoff) *pictures_.handoff = PictureHandoff{}; }
    // True when this adapter was started with a picture directory: S_IMG is accepted then, and a request that
    // sends no picture still runs the text-only path unchanged.
    bool pictures_configured() const { return !pictures_.dir.empty(); }

    void clear_pictures(uint32_t slot) {
        attached_[slot] = {};
        committed_[slot].clear();
    }

    // Prepared once per unit: the picture rows stay put for the whole run, so the same hand-off serves every chunk.
    bool prefill_unit_prepare() {
        if (!plan_.active()) return true;
        if (!picture_rows_host_.empty()) return true;
        return prepare_picture_rows();
    }

    // The cells this run embeds in place of its placeholder cells, indexed from cell 0 like Prefill::embd_rows.
    bool prepare_picture_rows() {
        picture_rows_host_.clear();
        picture_row_count_ = 0;
        if (!plan_.active()) return true;
        if (plan_.rows.empty() || plan_.rows.size() > static_cast<size_t>(pool_.geometry().per_slot)) {
            std::fprintf(stderr, "strata: Orin serving picture hand-off refused: %zu row cells against the owner's "
                                 "%u cells\n", plan_.rows.size(), pool_.geometry().per_slot);
            return false;
        }
        picture_rows_host_.assign(plan_.rows.size(), nullptr);
        for (size_t cell = 0; cell < plan_.rows.size(); ++cell) picture_rows_host_[cell] = plan_.rows[cell];
        picture_row_count_ = (uint32_t) picture_rows_host_.size();
        return true;
    }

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
        plan_ = {};
        turn_at_ = -1;
        picture_rows_host_.clear();
        picture_row_count_ = 0;
        mtp_pending_.clear();
        mtp_run_disabled_ = false;
        mtp_repaired_ = false;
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
        if (mtp_ && !mtp_->reset_slot(slot)) tx.fail("serving reset MTP state");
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
        if (mtp_) {
            if (saved->mtp_last_R.empty()) {
                if (!mtp_->reset_slot(slot)) tx.fail("serving MTP checkpoint fallback reset");
                owner.mtp_ready = false;
                mtp_run_disabled_ = true;
            } else {
                if (!mtp_->restore_checkpoint_residual(slot, saved->mtp_last_R))
                    tx.fail("serving MTP checkpoint residual restore");
                owner.mtp_ready = mtp_->slot_ready(slot);
                if (!owner.mtp_ready) mtp_run_disabled_ = true;
            }
            owner.mtp_draft_count = 0;
        }
        tx.finish();
        checkpoints_->record_restored(slot, run_checkpoint_.cells, current);
        owner.history.resize(run_checkpoint_.cells);
        owner.next = saved->next;
        owner.next_biased = saved->next_biased;
        owner.next_sampled = saved->next_sampled;
        run_checkpoint_.restored = true;
        std::fprintf(stderr, "strata: Orin serving checkpoint restored slot=%u generation=%llu original_cells=%u "
                             "reused_cells=%u target_pages=%u freed_pages=%u chain_bytes=%zu targets=%zu\n",
                     slot, (unsigned long long) gen, current, run_checkpoint_.cells, target_pages,
                     old_pages - target_pages, checkpoints_->bytes(slot),
                     checkpoints_->targets(slot).size());
        return true;
    }
    // What the cells this lease holds stand for, in prompt order: the pictures the reused prefix already held -
    // anything a shallower reuse left past that boundary is dropped - then the pictures this run recomputed at or
    // past it.  A run that replays its own prefix, or restores one, adds nothing of its own.
    orin_shared_vision::Ledger run_ledger(uint32_t slot) const {
        auto ledger = committed_[slot];
        orin_shared_vision::keep_pictures_under(ledger, reused_cells_);
        if (plan_.active()) {
            for (size_t i = 0; i < plan_.spans.size(); ++i) {
                if (plan_.spans[i].begin < reused_cells_) continue;
                ledger.keys.push_back(plan_.keys[i]);
                ledger.spans.push_back(plan_.spans[i]);
            }
        }
        return ledger;
    }

    bool admit_checkpoint_with_mtp(uint32_t slot, uint32_t cells) {
        if (!mtp_) return admit_checkpoint_(slot, *views_[slot], cells);
        return mtp_->admit_checkpoint &&
               mtp_->admit_checkpoint(slot, *views_[slot], cells, mtp_->checkpoint_residual_bytes);
    }
    bool save_mtp_residual(uint32_t slot, ServingCheckpointRecord& record) {
        if (!mtp_ || !owners_[slot].mtp_ready || mtp_run_disabled_) return true;
        const uint64_t bytes = mtp_->checkpoint_residual_bytes;
        if (!bytes || bytes % sizeof(float) || bytes / sizeof(float) > record.mtp_last_R.max_size()) return false;
        record.mtp_last_R.reserve(static_cast<size_t>(bytes / sizeof(float)));
        if (record.mtp_last_R.capacity() * sizeof(float) > bytes) return false;
        if (!mtp_->save_checkpoint_residual(slot, record.mtp_last_R))
            orin_four_slot::failstop("serving MTP checkpoint residual save");
        return record.mtp_last_R.size() * sizeof(float) == bytes &&
               record.mtp_last_R.capacity() * sizeof(float) <= bytes;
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
        // The model side decides what a checkpoint may cost (checkpoint_admit, generate.cpp).  Answering "not now"
        // is its business, and a chain is a cache: the request this run is finishing is already committed in the
        // pool, and its next turn reads from the chain's last record.  Ending the request over a snapshot nobody
        // could afford is the wrong way round.
        if (!admit_checkpoint_with_mtp(slot, cells)) {
            std::fprintf(stderr, "strata: Orin serving checkpoint skipped slot=%u generation=%llu cells=%u: the model "
                                 "side will not take a checkpoint here; this turn completes and its next turn reads "
                                 "from the chain's last record\n", slot, (unsigned long long) gen, cells);
            return true;
        }
        ServingCheckpointRecord record;
        record.cells = cells;
        record.next = owner.next;
        record.next_biased = owner.next_biased;
        record.next_sampled = owner.next_sampled;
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
        // A save the model side agreed to and then could not perform is said, and the request it was asked for
        // stands: the cells are committed, the reply is decoded, and the chain simply has one record less.
        // (What stays fatal here is the adapter's own inconsistency - a history or a page it cannot name - which is
        // a bug in this file, not a cost the model side declined.)
        if (!save_checkpoint_(slot, *views_[slot], record.ids, record.gdn, record.ple, record.tails,
                            record.dead, record.block_pos)) {
            std::fprintf(stderr, "strata: Orin serving checkpoint slot=%u generation=%llu cells=%u was not saved; "
                                 "this turn completes and its next turn reads from the chain's last record\n", slot,
                         (unsigned long long) gen, cells);
            return true;
        }
        if (!save_mtp_residual(slot, record)) {
            std::fprintf(stderr, "strata: Orin serving checkpoint: MTP residual save failed; record skipped\n");
            return true;
        }
        // A record names the pictures its cells hold.  A target that falls inside a picture is not saved at all:
        // half a picture's cells are not a prefix anything could restore, and refusing the save keeps the chain
        // honest rather than storing a record reuse would have to reject later.
        {
            // committed_[slot] was set when this run finished: it is what these cells hold.  Naming it here is the
            // record's picture identity; re-adding this run's plan would name a picture twice.
            bool splits = false;
            if (!orin_shared_vision::pictures_under_checkpoint(committed_[slot], cells, record.image_keys, splits)) {
                std::fprintf(stderr, "strata: Orin serving checkpoint target slot=%u generation=%llu cells=%u falls "
                                     "inside a picture: that target is not saved\n", slot,
                             (unsigned long long) gen, cells);
                return true;
            }
        }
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
    // The checkpoint a chat-turn boundary asks for, taken in the middle of the prompt read and before this turn's
    // reply is decoded.  Why the boundary is the place to stand on: the next turn of this conversation sends this
    // turn's prefix again and re-renders the reply - a thinking model's answer arrives stripped of its reasoning
    // and often with a `\n` appended - so the cells the next turn can reuse stop at the turn boundary, not at the
    // end of this run.  A record there is reusable by every later turn of this conversation; a record only at the
    // tail of one turn is reusable by none of them once the reply is re-rendered.
    //
    // Nothing here is required: the run has already committed these cells in the pool, and every path that cannot
    // take the record - a boundary inside a picture, the model side declining the cost, the save itself - logs what
    // it skipped and lets the turn finish.  That is how the engine treats this same boundary in its own batch read:
    // "A save that fails is said and the slot goes on without it (the turn after it reads more)"
    // (generate.cpp:21519, said at 21539-21541).
    void save_turn_checkpoint(uint32_t slot, uint64_t gen, uint32_t cells) {
        if (!checkpoints_ || !checkpoints_->enabled() || !admit_checkpoint_ || !save_checkpoint_) return;
        const auto decision = checkpoints_->save_decision(slot, cells, true);
        if (decision == ServingCheckpointSave::none) return;
        if (decision == ServingCheckpointSave::exact) {
            checkpoints_->touch(slot, cells);
            return;
        }
        const auto& owner = owners_[slot];
        if (cells != pool_.cells(owner.handle) || cells != owner.history.size()) {
            std::fprintf(stderr, "strata: Orin serving checkpoint boundary slot=%u generation=%llu cells=%u does not "
                                 "match the owner's %u cells and %zu history entries: nothing saved\n", slot,
                         (unsigned long long) gen, cells, pool_.cells(owner.handle), owner.history.size());
            return;
        }
        ServingCheckpointRecord record;
        record.cells = cells;
        // No decoded next-state belongs at a turn boundary: this unit prefilled up to it and decoded nothing from
        // it, so the owner's next token belongs to some other cell.  -1 names that honestly, and select() is what
        // refuses such a record for a request that would decode straight from it.
        record.next = -1;
        record.ids.reserve(cells);
        for (const auto token : owner.history) {
            if (token < 0 || token > INT32_MAX) return;
            record.ids.push_back((int32_t) token);
        }
        record.pages.reserve(pages(cells));
        for (uint32_t i = 0; i < pages(cells); ++i) {
            uint32_t page = 0;
            if (!pool_.page(owner.handle, i, page)) return;
            record.pages.push_back(page);
        }
        // A boundary inside a picture is not a boundary: half a picture's cells are not a prefix anything could
        // restore, and no turn marker lands inside an image span in a real chat template.  Refusing the save keeps
        // the chain honest rather than storing a record reuse would have to reject later.
        bool splits = false;
        if (!orin_shared_vision::pictures_under_checkpoint(run_ledger(slot), cells, record.image_keys, splits)) {
            std::fprintf(stderr, "strata: Orin serving checkpoint target slot=%u generation=%llu cells=%u falls "
                                 "inside a picture: that target is not saved\n", slot,
                         (unsigned long long) gen, cells);
            return;
        }
        if (!admit_checkpoint_with_mtp(slot, cells)) {
            std::fprintf(stderr, "strata: Orin serving checkpoint skipped at the turn boundary slot=%u "
                                 "generation=%llu cells=%u: the model side will not take a checkpoint here; this turn "
                                 "completes and its next turn reads from the chain's last record\n", slot,
                         (unsigned long long) gen, cells);
            return;
        }
        if (!save_checkpoint_(slot, *views_[slot], record.ids, record.gdn, record.ple, record.tails,
                            record.dead, record.block_pos)) {
            std::fprintf(stderr, "strata: Orin serving checkpoint at the turn boundary slot=%u generation=%llu "
                                 "cells=%u was not saved; this turn completes and its next turn reads from the "
                                 "chain's last record\n", slot, (unsigned long long) gen, cells);
            return;
        }
        if (!save_mtp_residual(slot, record)) {
            std::fprintf(stderr, "strata: Orin serving turn checkpoint: MTP residual save failed; record skipped\n");
            return;
        }
        const uint32_t saved_pages = (uint32_t) record.pages.size();
        const auto removed = checkpoints_->insert(slot, std::move(record));
        for (const auto gone : removed)
            std::fprintf(stderr, "strata: Orin serving checkpoint victim slot=%u generation=%llu cells=%u "
                                 "targets=%zu\n", slot, (unsigned long long) gen, gone,
                         checkpoints_->targets(slot).size());
        std::fprintf(stderr, "strata: Orin serving checkpoint saved slot=%u generation=%llu cells=%u pages=%u "
                             "chain=%zu chain_bytes=%zu targets=%zu turn_boundary=1\n", slot,
                     (unsigned long long) gen, cells, saved_pages, checkpoints_->checkpoints(slot).size(),
                     checkpoints_->bytes(slot), checkpoints_->targets(slot).size());
    }
    bool contract_map(uint32_t slot, uint32_t cells) {
        auto& owner = owners_[slot];
        const uint32_t old = pool_.cells(owner.handle);
        if (cells == old) return true;
        if (!cells || cells > old) return false;
        Pool::Ticket ticket;
        if (!pool_.checkpoint_restore(owner.handle, cells, ticket)) return false;
        MapTransaction tx(pool_, ticket);
        if (pages(cells) < pages(old)) tx.clear_suffix(*views_[slot], pages(old), staging_);
        tx.finish();
        return true;
    }
    bool commit_pending(uint32_t slot, bool launch_next) {
        auto& owner = owners_[slot];
        const int n = mtp_pending_.consumed();
        if (!mtp_ || !mtp_pending_.active() || n < 1 || n > mtp_pending_.accepted() ||
            owner.history.size() != mtp_pending_.pos()) return false;
        const uint32_t old = mtp_pending_.pos(), end = mtp_pending_.occupied();
        std::array<int32_t, 3> drafts{};
        int nd = 0;
        if (!offer_pictures()) orin_four_slot::failstop("serving MTP commit picture hand-off");
        const bool committed = mtp_->commit_window(slot, n, launch_next, drafts.data(), nd);
        withdraw_pictures();
        if (!committed || nd < 0 || nd > mtp_width_ - 1 || (!launch_next && nd != 0))
            orin_four_slot::failstop("serving MTP window commit");
        if (!contract_map(slot, end)) orin_four_slot::failstop("serving MTP map contraction");
        for (int i = 0; i < n; ++i) owner.history.push_back(mtp_pending_.token_at(i));
        owner.mtp_ready = mtp_->slot_ready(slot);
        owner.mtp_draft_count = owner.mtp_ready ? nd : 0;
        owner.mtp_drafts = drafts;
        owner.mtp_drafts_spec_q = mtp_pending_spec_q_;
        mtp_accepted_ += static_cast<uint64_t>(n - 1);
        uint32_t nonidentity = 0;
        for (uint32_t i = pages(old); i < pages(end); ++i) {
            uint32_t page = 0;
            if (!pool_.page(owner.handle, i, page)) orin_four_slot::failstop("serving MTP committed page missing");
            nonidentity += i != page;
            if (run_checkpoint_.restored && run_checkpoint_.released_page_count &&
                std::binary_search(run_checkpoint_.released_pages.get(),
                                   run_checkpoint_.released_pages.get() + run_checkpoint_.released_page_count, page))
                ++run_checkpoint_.recycled_pages;
        }
        witness_(slot, owner.handle.generation, old, end, nonidentity, pool_.allocated_pages());
        mtp_pending_.clear();
        return check_memory("after serving MTP commit");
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
        if (!offer_pictures()) tx.fail("serving picture hand-off refused before a step");
        const bool stepped = step_(slot, *views_[slot], token, pos, next);
        if (!stepped || next < 0 || next >= vocab_) tx.fail("serving step result");
        if (mtp_ && !mtp_run_disabled_) {
            if (!mtp_->single_step(slot, token, pos, next)) tx.fail("serving MTP single step");
            owner.mtp_ready = mtp_->slot_ready(slot);
        }
        withdraw_pictures();
        tx.finish();
        if (owner.logprobs_k >= 0) {
            owner.next_lp.clear();
            if (!logprob_reader_ || !logprob_reader_(slot, next, owner.logprobs_k, owner.next_lp) || owner.next_lp.empty())
                owner.next_lp = "nan";
        } else {
            owner.next_lp.clear();
        }
        owner.history.push_back(token);
        owner.next = next;
        owner.next_biased = !owner.logit_bias.empty();
        owner.next_sampled = orin_shared_serve::serving_sampling_alters_draw(owner.sampling);
        witness_(slot, owner.handle.generation, pos, pos + 1, nonidentity, pool_.allocated_pages());
        return check_memory("after serving step");
    }
public:
    Adapter(Pool& pool, const std::array<SessionState*, Pool::slot_count>& views,
            Reset reset, Prefill prefill, Step step, Memory memory, Witness witness,
            std::vector<int32_t> staging = {}, PicturePaths pictures = {})
        : pool_(pool), views_(views), reset_(reset), prefill_(prefill), step_(step), memory_(memory), witness_(witness),
          staging_(std::move(staging)), pictures_(std::move(pictures)) {
        if (staging_.empty()) staging_.resize(pages(pool.geometry().per_slot), -1);
        if (pool.geometry().block != Pool::block_cells || staging_.size() != pages(pool.geometry().per_slot) ||
            std::any_of(views_.begin(), views_.end(), [](auto s) { return !s; }))
            throw std::invalid_argument("incompatible serving session views");
        prompt_.reserve(pool.geometry().per_slot);
        for (auto& owner : owners_) {
            owner.history.reserve(pool.geometry().per_slot);
            // A formatted float plus twenty id/value pairs fits well within this bound.
            owner.next_lp.reserve(2048);
            owner.emitted_lp.reserve(2048);
        }
    }
    // Attach only before the first lease. No allocations or behavior change on
    // the original path when this setter is never called.
    void set_mtp(MtpHooks hooks, int spec_width) {
        if (run_.pool || mtp_ || spec_width < 2 || spec_width > 4 ||
            std::any_of(owners_.begin(), owners_.end(), [](const Owner& o) { return o.handle.pool != 0; }) ||
            !hooks.begin_run || !hooks.reset_slot || !hooks.slot_ready || !hooks.prefill_chunk || !hooks.single_step ||
            !hooks.repair_continuation || !hooks.draft_step || !hooks.verify_window || !hooks.commit_window ||
            !hooks.read_row_logprob || !hooks.save_checkpoint_residual || !hooks.restore_checkpoint_residual ||
            !hooks.admit_checkpoint || !hooks.checkpoint_residual_bytes)
            throw std::invalid_argument("invalid Orin serving MTP hooks");
        mtp_ = std::move(hooks);
        mtp_width_ = spec_width;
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

    // Open the sampling path on this adapter, exactly once and before any run is active.  A lane started without
    // this call has no sampling path at all: it answers S_CFG with invalid_request and every run stays greedy.
    bool enable_sampling(Configure configure) {
        if (run_.pool || !configure || configure_) return false;
        configure_ = std::move(configure);
        return true;
    }
    // Keep older host adapters usable; they have no bias installer and must not silently accept one.
    template<class F, std::enable_if_t<std::is_invocable_r_v<bool, F&, uint32_t, uint64_t, uint32_t,
                                      const strata::kernels::SamplerParams&> &&
                                      !std::is_invocable_v<F&, uint32_t, uint64_t, uint32_t,
                                      const strata::kernels::SamplerParams&, const std::vector<float>&>, int> = 0>
    bool enable_sampling(F configure) {
        return enable_sampling(Configure([configure = std::move(configure)](uint32_t slot, uint64_t gen,
            uint32_t cells, int64_t, const strata::kernels::SamplerParams& params, const std::vector<float>& bias) mutable {
                return bias.empty() && configure(slot, gen, cells, params);
            }));
    }
    template<class F, std::enable_if_t<std::is_invocable_r_v<bool, F&, uint32_t, uint64_t, uint32_t,
                                      const strata::kernels::SamplerParams&, const std::vector<float>&>, int> = 0>
    bool enable_sampling(F configure) {
        return enable_sampling(Configure([configure = std::move(configure)](uint32_t slot, uint64_t gen,
            uint32_t cells, int64_t, const strata::kernels::SamplerParams& params, const std::vector<float>& bias) mutable {
                return configure(slot, gen, cells, params, bias);
            }));
    }
    bool sampling_enabled() const { return static_cast<bool>(configure_); }

    bool enable_logprobs(LogprobReader reader) {
        if (run_.pool || !reader || logprob_reader_) return false;
        logprob_reader_ = std::move(reader);
        return true;
    }
    bool logprobs_enabled() const { return static_cast<bool>(logprob_reader_); }

    bool apply_logprobs(uint32_t slot, uint64_t gen, int top_k, Error& error, std::string& reply) {
        if (slot >= owners_.size() || run_.pool || !logprobs_enabled() || top_k < 0 || top_k > 20) {
            error = Error::invalid_request; return false;
        }
        if (!live(slot, gen)) { error = Error::stale; return false; }
        owners_[slot].logprobs_k = top_k;
        reply = "S_LP " + std::to_string(slot) + " " + std::to_string(gen);
        return true;
    }
    bool token_logprob(uint32_t slot, uint64_t gen, std::string& clause) const {
        if (!active(slot, gen) || owners_[slot].logprobs_k < 0) return false;
        const auto& value = owners_[slot].emitted_lp;
        clause = value.empty() ? "nan" : value;
        return true;
    }

    // S_CFG: the sampling this lease's next run draws with.  Nothing about the lease's cells, pictures or history
    // changes - only what its next decode draws - and the parameters belong to the lease, not to the pool: the run's
    // preflight installs them for that lease, and the run ending puts the lease back to greedy.  A lease that never
    // names a sampling draws greedy, exactly as every lease has always done.
    bool apply_sampling(uint32_t slot, uint64_t gen, const strata::kernels::SamplerParams& params,
                        Error& error, std::string& reply) {
        if (slot >= owners_.size()) {
            error = Error::invalid_request;
            return false;
        }
        if (run_.pool) {
            std::fprintf(stderr, "strata: Orin serving sampling refused: a run is active on slot %u\n", slot);
            error = Error::invalid_request;
            return false;
        }
        if (!configure_) {
            std::fprintf(stderr, "strata: Orin serving sampling refused: this engine was started without "
                                 "--orin-shared-sampling, so no run names its own sampling\n");
            error = Error::invalid_request;
            return false;
        }
        if (!live(slot, gen)) { error = Error::stale; return false; }
        // The parser bounds every field; this is the same rule restated where the parameters become model state, so
        // a caller that built them some other way cannot install what the wire would have refused.
        if (params.temperature < 0.0f || params.top_k < 0 || params.top_k > 64 || params.top_p < 0.0f ||
            params.top_p > 1.0f || params.min_p < 0.0f || params.min_p > 1.0f || params.min_keep < 1 ||
            params.min_keep > 64 || params.penalty_last_n < 0 || params.penalty_last_n > 4096) {
            error = Error::invalid_request;
            return false;
        }
        strata::kernels::SamplerParams fresh = params;
        // The wire cannot name these, and a frame must not smuggle them in: no device logit bias, no Gumbel pick,
        // and the draw counter starts with the run (the model side advances it per decoded token).
        fresh.logit_bias = nullptr;
        fresh.gumbel = false;
        fresh.counter = 0;
        // temperature <= 0 is the argmax path, and the argmax kernel still applies a penalty window when one is
        // named (sampler.cu: sampler_greedy_kernel takes the history and penalty_last_n), so a penalty at
        // temperature 0 is a real request and not a contradiction.
        fresh.greedy = fresh.temperature <= 0.0f;
        // Installed where the sampler state lives, outside any captured graph.  This is also where a penalty window
        // the model side cannot supply is refused: sample_tokens exits the process if penalty_last_n > 0 reaches it
        // with no history, so a run that cannot install its history is refused before it starts.
        if (!configure_(slot, gen, 0, -1, fresh, {})) {
            std::fprintf(stderr, "strata: Orin serving sampling refused for slot=%u generation=%llu: the model side "
                                 "cannot install these parameters (penalties need the penalty-history window this "
                                 "engine was started with)\n", slot, (unsigned long long) gen);
            error = Error::invalid_request;
            return false;
        }
        auto& owner = owners_[slot];
        owner.sampling = fresh;
        owner.sampling_named = true;
        reply = "S_CFG " + std::to_string(slot) + " " + std::to_string(gen);
        std::fprintf(stderr, "strata: Orin serving sampling set slot=%u generation=%llu greedy=%d temperature=%.6g "
                             "top_k=%d top_p=%.6g min_p=%.6g min_keep=%d penalty_last_n=%d penalty_repeat=%.6g "
                             "penalty_freq=%.6g penalty_present=%.6g seed=%llu\n", slot, (unsigned long long) gen,
                     fresh.greedy ? 1 : 0, fresh.temperature, fresh.top_k, fresh.top_p, fresh.min_p, fresh.min_keep,
                     fresh.penalty_last_n, fresh.penalty_repeat, fresh.penalty_freq, fresh.penalty_present,
                     (unsigned long long) fresh.seed);
        return true;
    }
    std::vector<uint32_t> checkpoint_cells(uint32_t slot) const {
        std::vector<uint32_t> out;
        if (!checkpoints_) return out;
        for (const auto& r : checkpoints_->checkpoints(slot)) out.push_back(r.cells);
        return out;
    }
    std::vector<int64_t> checkpoint_targets(uint32_t slot) const {
        return checkpoints_ ? checkpoints_->targets(slot) : std::vector<int64_t>{};
    }

    // Reads one picture file, bounded: the engine never reads more than the per-picture bound it will accept.
    static bool read_picture_file(const std::string& path, std::vector<uint8_t>& out, std::string& err) {
        std::ifstream in(path, std::ios::binary | std::ios::ate);
        if (!in) { err = "the picture file cannot be opened"; return false; }
        const std::streamoff size = in.tellg();
        if (size <= 0) { err = "the picture file is empty"; return false; }
        if (uint64_t(size) > orin_shared_vision::kMaxImageBytes) {
            err = "the picture file is over the per-picture byte bound";
            return false;
        }
        out.resize(size_t(size));
        in.seekg(0);
        if (!in.read(reinterpret_cast<char*>(out.data()), size)) { err = "the picture file was read short"; return false; }
        return true;
    }

    // S_IMG: the pictures this lease names for its next run.  The grids come from the wire, the rows from the
    // engine's picture directory, and the identity is hashed from the rows themselves, so the same placeholder ids
    // and the same grid with different bytes are recorded as a different picture.
    bool attach_images(uint32_t slot, uint64_t gen, uint32_t count, std::string_view clause, Error& error,
                       std::string& reply) {
        if (slot >= attached_.size() || count > orin_shared_vision::kMaxImagesPerOwner) {
            error = Error::invalid_request;
            return false;
        }
        if (run_.pool) {
            std::fprintf(stderr, "strata: Orin serving picture attach refused: a run is active on slot %u\n", slot);
            error = Error::invalid_request;
            return false;
        }
        if (!live(slot, gen)) { error = Error::stale; return false; }
        if (pictures_.dir.empty() || pictures_.n_embd <= 0) {
            std::fprintf(stderr, "strata: Orin serving picture attach refused: this engine was started without a "
                                 "picture directory, so no picture is accepted\n");
            error = Error::invalid_request;
            return false;
        }
        if (!count) {
            // Count zero: this lease names no picture for its next run.  What its committed cells already hold is a
            // separate matter - the ledger keeps that, and reuse across it still needs the picture re-named.
            attached_[slot] = {};
            reply = "S_IMG " + std::to_string(slot) + " " + std::to_string(gen) + " 0";
            std::fprintf(stderr, "strata: Orin serving pictures cleared slot=%u generation=%llu\n", slot,
                         (unsigned long long) gen);
            return true;
        }
        std::vector<orin_shared_vision::ImageSource> sources;
        if (!orin_shared_vision::parse_image_clause(clause, sources) || sources.size() != count) {
            error = Error::invalid_request;
            return false;
        }
        Attached fresh;
        std::string err;
        for (const auto& source : sources) {
            std::vector<uint8_t> bytes;
            if (!read_picture_file(pictures_.dir + "/" + source.id + ".sve1", bytes, err)) {
                std::fprintf(stderr, "strata: Orin serving picture %s refused: %s\n", source.id.c_str(), err.c_str());
                error = Error::invalid_request;
                return false;
            }
            std::vector<orin_shared_vision::ImageRecord> one;
            if (!orin_shared_vision::read_records(bytes, static_cast<uint32_t>(pictures_.n_embd), one, err) ||
                one.size() != 1) {
                std::fprintf(stderr, "strata: Orin serving picture %s refused: %s\n", source.id.c_str(), err.c_str());
                error = Error::invalid_request;
                return false;
            }
            if (one[0].nx != source.nx || one[0].ny != source.ny) {
                std::fprintf(stderr, "strata: Orin serving picture %s refused: the file holds a %ux%u grid and the "
                                     "request names %ux%u\n", source.id.c_str(), one[0].nx, one[0].ny, source.nx,
                             source.ny);
                error = Error::invalid_request;
                return false;
            }
            if (fresh.embeddings.size() + one[0].rows * one[0].width >
                orin_shared_vision::kMaxOwnerImageBytes / sizeof(float)) {
                std::fprintf(stderr, "strata: Orin serving picture %s refused: this owner's pictures exceed the "
                                     "per-owner embedding bound\n", source.id.c_str());
                error = Error::capacity;
                return false;
            }
            const size_t at = fresh.embeddings.size();
            if (!orin_shared_vision::append_record_rows(bytes, one[0], fresh.embeddings)) {
                std::fprintf(stderr, "strata: Orin serving picture %s refused: its rows are not in the file\n",
                             source.id.c_str());
                error = Error::invalid_request;
                return false;
            }
            one[0].offset = at;
            fresh.keys.push_back(orin_shared_vision::image_key(one[0], fresh.embeddings));
            fresh.sources.push_back(source);
            fresh.records.push_back(one[0]);
        }
        fresh.attached = true;
        attached_[slot] = std::move(fresh);
        uint64_t cells = 0;
        for (const auto& record : attached_[slot].records) cells += record.rows;
        reply = "S_IMG " + std::to_string(slot) + " " + std::to_string(gen) + " " + std::to_string(count);
        std::fprintf(stderr, "strata: Orin serving pictures attached slot=%u generation=%llu count=%u cells=%llu "
                             "bytes=%llu\n", slot, (unsigned long long) gen, count, (unsigned long long) cells,
                     (unsigned long long) attached_[slot].embeddings.size() * sizeof(float));
        return true;
    }

    // Builds this run's picture plan and works out the cell its reuse has to stop at.  A lease with no attached
    // picture and no placeholder cell keeps the text-only path untouched, including its checkpoint choice.
    bool reconcile_pictures(uint32_t slot, uint32_t prompt_cells, uint32_t& ceiling, Error& error) {
        plan_ = {};
        ceiling = prompt_cells;
        const Attached& picture = attached_[slot];
        uint32_t pads = 0;
        for (int64_t token : prompt_) if (token == (int64_t) orin_shared_vision::kImagePadToken) ++pads;
        if (!picture.attached) {
            if (pads) {
                std::fprintf(stderr, "strata: Orin serving request refused: the prompt carries %u <|image_pad|> "
                                     "cells and this lease names no picture\n", pads);
                error = Error::invalid_request;
                return false;
            }
            return true;
        }
        std::string err;
        if (!orin_shared_vision::build_plan(prompt_, picture.sources, picture.records, picture.embeddings,
                                            static_cast<uint32_t>(pictures_.n_embd), pool_.geometry().per_slot,
                                            orin_shared_vision::kRotaryCells, plan_, err)) {
            std::fprintf(stderr, "strata: Orin serving picture request refused: %s\n", err.c_str());
            plan_ = {};
            error = Error::invalid_request;
            return false;
        }
        size_t embedded = 0;
        for (const float* row : plan_.rows) if (row) ++embedded;
        std::fprintf(stderr, "strata: Orin serving picture plan slot=%u generation=%llu pictures=%zu cells=%u-%u "
                             "embedded=%zu table_cells=%zu rotary_shift=%lld\n", slot,
                     (unsigned long long) owners_[slot].handle.generation, plan_.spans.size(),
                     plan_.spans.front().begin, plan_.spans.back().end, embedded, plan_.table.size() / 3,
                     (long long) plan_.delta);
        // Reuse stops in front of the first picture this lease's committed cells do not already hold unchanged.  A
        // committed boundary that falls inside one of this request's pictures is not a refusal on its own: it only
        // says reuse may not cross that picture's first cell, and the preflight capacity check does the rest.
        for (size_t i = 0; i < plan_.spans.size(); ++i) {
            if (!orin_shared_vision::holds_picture(committed_[slot], plan_.spans[i], plan_.keys[i])) {
                ceiling = plan_.spans[i].begin;
                break;
            }
        }
        return true;
    }

    bool apply_logit_bias(uint32_t slot, uint64_t gen, std::string_view clause, int64_t vocab,
                          Error& error, std::string& reply) {
        if (slot >= owners_.size() || run_.pool || !sampling_enabled()) {
            error = Error::invalid_request; return false;
        }
        if (!live(slot, gen)) { error = Error::stale; return false; }
        std::vector<float> parsed;
        std::string parse_err;
        if (vocab <= 0 || vocab > std::numeric_limits<int>::max() ||
            !strata::core::parse_logit_bias(std::string(clause), static_cast<int>(vocab), parsed, parse_err)) {
            std::fprintf(stderr, "strata: Orin serving logit bias refused: %s\n", parse_err.c_str());
            error = Error::invalid_request; return false;
        }
        owners_[slot].logit_bias = std::move(parsed);
        reply = "S_BIAS " + std::to_string(slot) + " " + std::to_string(gen);
        return true;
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
        owner.mtp_ready = false;
        owner.mtp_draft_count = 0;
        owner.logprobs_k = -1;
        owner.next_lp.clear();
        owner.emitted_lp.clear();
        owner.logit_bias.clear();
        owner.next_biased = false;
        owner.next_sampled = false;
        owner.history.clear();
        owner.next = -1;
        owner.sampling = greedy_serving_sampling();
        owner.sampling_named = false;
        clear_pictures(slot);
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
        owner.mtp_ready = false;
        owner.mtp_draft_count = 0;
        owner.logprobs_k = -1;
        owner.next_lp.clear();
        owner.emitted_lp.clear();
        owner.logit_bias.clear();
        owner.next_biased = false;
        owner.next_sampled = false;
        owner.history.clear();
        owner.next = -1;
        owner.sampling = greedy_serving_sampling();
        owner.sampling_named = false;
        clear_pictures(slot);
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
        // Pictures are reconciled before any reuse decision: the plan says which cells are a picture, and the
        // ceiling says the first cell reuse may not cross because the picture there is not the one this lease holds.
        uint32_t picture_ceiling = static_cast<uint32_t>(prompt_.size());
        if (!reconcile_pictures(slot, static_cast<uint32_t>(prompt_.size()), picture_ceiling, error)) {
            run_checkpoint_ = {};
            return false;
        }
        const uint32_t current_pages = pages(current);
        const bool exact = prompt_.size() >= current && static_cast<uint64_t>(picture_ceiling) >= current &&
                           std::equal(owner.history.begin(), owner.history.end(), prompt_.begin());
        run_checkpoint_ = {};
        uint32_t reused_cells = current;
        std::vector<uint64_t> held_keys;
        ServingCheckpointSelection selected;
        const auto reuse = orin_shared_serve::select_serving_reuse(
            checkpoints_ ? &*checkpoints_ : nullptr, slot, prompt_, current, picture_ceiling,
            exact, !owner.logit_bias.empty(), owner.next_biased, selected, owner.logprobs_k >= 0,
            orin_shared_serve::serving_sampling_alters_draw(owner.sampling), owner.next_sampled);
        if (reuse == orin_shared_serve::ServingReuse::refused) { error = Error::prefix; return false; }
        if (reuse == orin_shared_serve::ServingReuse::checkpoint) {
            if (!validate_checkpoint_pages(owner.handle, selected.pages))
                orin_four_slot::failstop("serving checkpoint page identity changed");
            reused_cells = selected.cells;
            held_keys = selected.image_keys;
            run_checkpoint_.selected = true;
            run_checkpoint_.cells = selected.cells;
            run_checkpoint_.pages = std::move(selected.pages);
        } else {
            std::vector<uint64_t> covered;
            bool splits = false;
            if (!orin_shared_vision::pictures_under_checkpoint(committed_[slot], reused_cells, covered, splits)) {
                std::fprintf(stderr, "strata: Orin serving picture reuse refused: the committed %u cells end inside "
                                     "a picture\n", reused_cells);
                plan_ = {};
                error = Error::prefix;
                return false;
            }
            held_keys = std::move(covered);
        }
        // The reused cells must hold exactly the pictures this request puts in front of them, in the same order.
        // Same placeholder ids and same grid with different bytes is a different picture and blocks reuse across it.
        if (!held_keys.empty() || plan_.active()) {
            if (!orin_shared_vision::pictures_match(held_keys, plan_.keys, plan_.spans, reused_cells)) {
                std::fprintf(stderr, "strata: Orin serving picture reuse refused: the %u reused cells hold %zu "
                                     "picture(s) and this request puts %u in front of them (a changed picture blocks "
                                     "reuse across itself)\n", reused_cells, held_keys.size(),
                             static_cast<unsigned>(plan_.keys.size()));
                run_checkpoint_ = {};
                plan_ = {};
                error = Error::prefix;
                return false;
            }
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
        // Where this conversation's next turn begins inside this prompt: the last cell that opens a chat turn,
        // strictly past the cells this run reuses.  The search is the one the engine makes for the boundary it
        // checkpoints in a prompt read (generate.cpp:25772-25779) and in its batch read (generate.cpp:23440-23445):
        // from the last cell backwards, and never at or behind the reuse point, because
        // a boundary the run already reuses stands for cells it is not reading.  A prompt that names no such cell -
        // a raw completion, or a turn whose whole prompt was already reused - asks for no boundary checkpoint.
        turn_at_ = -1;
        if (checkpoints_ && checkpoints_->enabled() && checkpoints_->turn_token() >= 0)
            for (int64_t i = static_cast<int64_t>(prompt_.size()) - 1; i > static_cast<int64_t>(reused_cells); --i)
                if (prompt_[static_cast<size_t>(i)] == checkpoints_->turn_token()) { turn_at_ = i; break; }
        reused = reused_cells;
        reused_cells_ = reused_cells;
        limit_ = static_cast<uint32_t>(target);
        vocab_ = vocab;
        if (plan_.active() && !plan_.extend_to(static_cast<uint32_t>(target), pool_.geometry().per_slot)) {
            std::fprintf(stderr, "strata: Orin serving picture request refused: the rotary table would not fit the "
                                 "owner's %u cells\n", pool_.geometry().per_slot);
            run_checkpoint_ = {};
            plan_ = {};
            error = Error::capacity;
            return false;
        }
        // This run draws with its own lease's sampling - the parameters its S_CFG frame named, or greedy for a lease
        // that named none.  Installed per run, from the lease, so a frame one lease sent cannot reach another's run.
        // It is host state outside every captured graph (verify.hpp: set_sampling and set_history run outside the
        // graph), so the graph witness counts this run reports do not move with it.
        if (configure_ && !configure_(slot, gen, (uint32_t) prompt_.size(), prompt_.back(), owner.sampling, owner.logit_bias)) {
            std::fprintf(stderr, "strata: Orin serving sampling could not be installed for slot=%u generation=%llu: "
                                 "the run is refused\n", slot, (unsigned long long) gen);
            run_checkpoint_ = {};
            plan_ = {};
            error = Error::invalid_request;
            return false;
        }
        run_ = owner.handle;
        if (mtp_) {
            mtp_pending_.clear();
            // An exact full-prompt reuse skips prefill_unit entirely. Do not let its first T=1 step mark a
            // drafter ready when the reused draft prefix was already unavailable. A selected checkpoint may
            // restore it later, so defer that decision to restore_selected_checkpoint.
            mtp_run_disabled_ = reused_cells && !owner.mtp_ready && !run_checkpoint_.selected;
            mtp_repaired_ = false;
            mtp_windows_ = mtp_proposed_ = mtp_accepted_ = mtp_fallback_ = 0;
            owners_[slot].mtp_draft_count = 0;
            if (!mtp_->begin_run(slot, static_cast<uint32_t>(prompt_.size()), reused_cells_, !mtp_run_disabled_))
                orin_four_slot::failstop("serving MTP run setup");
        }
        return true;
    }
    bool prefill_unit(uint32_t slot, uint64_t gen, std::string_view, bool& completed) {
        if (!active(slot, gen)) return false;
        if (run_checkpoint_.selected && !run_checkpoint_.restored && !restore_selected_checkpoint(slot, gen)) return false;
        auto& owner = owners_[slot];
        if (!prefill_unit_prepare()) return false;
        const uint32_t pos = pool_.cells(owner.handle);
        const uint32_t length = static_cast<uint32_t>(prompt_.size());
        if (pos != owner.history.size() || pos >= length) return false;
        if (mtp_ && !mtp_repaired_) {
            mtp_repaired_ = true;
            if (reused_cells_ && !owner.mtp_ready) mtp_run_disabled_ = true;
            if (reused_cells_ && owner.mtp_ready && !mtp_run_disabled_) {
                if (!offer_pictures()) return false;
                const bool repaired = mtp_->repair_continuation(slot, prompt_[reused_cells_], reused_cells_);
                withdraw_pictures();
                if (!repaired) { owner.mtp_ready = false; mtp_run_disabled_ = true; }
            }
        }
        completed = pos == length - 1;
        if (completed) return grow_step(slot, prompt_.back());
#ifdef STRATA_ORIN_CANONICAL_BOUNDARY_EXPERIMENT
        const auto boundary = orin_boundary_experiment::next(pos, length, chunk_, true);
        if (boundary.op == orin_boundary_experiment::Op::invalid) return false;
        if (boundary.op == orin_boundary_experiment::Op::verify) return grow_step(slot, prompt_[pos]);
        uint32_t end = boundary.end;
#else
        uint32_t end = pos + std::min(chunk_, length - 1 - pos);
#endif
        // A chunk stops at this conversation's turn boundary when one falls inside it.  The checkpoint this unit
        // takes then stands for whole turns - the cells the next turn will send again - instead of a turn cut in
        // half, and the last prompt cell is still read the way it always was: by grow_step, which is what leaves a
        // real next token behind for decode().  The clamp cannot empty a unit: it applies only past `pos`.
        if (turn_at_ > 0 && static_cast<uint64_t>(turn_at_) > pos && static_cast<uint64_t>(turn_at_) <= end)
            end = static_cast<uint32_t>(turn_at_);
        Pool::Ticket ticket;
        if (!check_memory("before serving prefill") || !pool_.grow(owner.handle, end, ticket)) return false;
        MapTransaction tx(pool_, ticket);
        const uint32_t old_pages = pages(pos), new_pages = pages(end);
        const auto nonidentity = tx.install(*views_[slot], old_pages, staging_);
        count_checkpoint_reuse(ticket, old_pages, new_pages);
        if (!offer_pictures()) tx.fail("serving picture hand-off refused before a prefill");
        if (mtp_ && !mtp_run_disabled_ &&
            !mtp_->prefill_chunk(slot, prompt_.data() + pos + 1, end - pos, pos))
            tx.fail("serving MTP prompt prefill setup");
        const bool ran = prefill_(slot, *views_[slot], prompt_.data() + pos, end - pos, pos);
        if (!ran) tx.fail("serving prefill result");
        if (mtp_ && !mtp_run_disabled_) owner.mtp_ready = mtp_->slot_ready(slot);
        withdraw_pictures();
        tx.finish();
        owner.history.insert(owner.history.end(), prompt_.begin() + pos, prompt_.begin() + end);
        witness_(slot, gen, pos, end, nonidentity, pool_.allocated_pages());
        // The unit ended exactly on the turn boundary: take the chain's record there, before this turn's reply is
        // decoded.  Whatever it cannot do, it reports and the turn goes on.
        if (turn_at_ > 0 && static_cast<uint32_t>(turn_at_) == end) save_turn_checkpoint(slot, gen, end);
        return check_memory("after serving prefill");
    }
    bool decode(uint32_t slot, uint64_t gen, int64_t& token) {
        if (!active(slot, gen)) return false;
        if (run_checkpoint_.selected && !run_checkpoint_.restored && !restore_selected_checkpoint(slot, gen)) return false;
        auto& owner = owners_[slot];
        auto emit_pending = [&]() {
            orin_shared_serve::MtpPendingWindow::Emission e;
            if (!mtp_pending_.take(e)) return false;
            token = e.token;
            owner.next = e.next;
            owner.next_biased = !owner.logit_bias.empty();
            owner.next_sampled = orin_shared_serve::serving_sampling_alters_draw(owner.sampling);
            if (owner.logprobs_k >= 0) {
                owner.emitted_lp = std::move(e.logprob);
                owner.next_lp = std::move(e.next_logprob);
            }
            return true;
        };
        if (mtp_pending_.active()) {
            if (!mtp_pending_.exhausted()) return emit_pending();
            // The commit hook has no capacity argument. Launch a full-width draft only if the complete next
            // window fits; otherwise draft_step receives the exact smaller bound after the commit.
            const uint32_t end = mtp_pending_.occupied();
            const bool launch = end <= limit_ && limit_ - end >= static_cast<uint32_t>(mtp_width_) &&
                                !(!owner.sampling.greedy && !owner.logit_bias.empty());
            if (!commit_pending(slot, launch)) return false;
        }
        if (owner.history.size() < prompt_.size() || owner.history.size() >= limit_ ||
            owner.next < 0 || owner.next >= vocab_) return false;
        const auto candidate = owner.next;
        const uint32_t pos = pool_.cells(owner.handle);
        if (pos != owner.history.size() || pos >= limit_) return false;
        const bool greedy = owner.sampling.greedy;
        const bool biased = !owner.logit_bias.empty();
        if (mtp_ && orin_shared_serve::mtp_may_propose(true, owner.mtp_ready && !mtp_run_disabled_,
                                                       greedy, biased, limit_ - pos)) {
            const int max_drafts = std::min<int>(mtp_width_ - 1, static_cast<int>(limit_ - pos - 1));
            std::array<int32_t, 3> drafts{};
            int nd = 0;
            bool use_q = false;
            if (owner.mtp_draft_count) {
                nd = std::min(max_drafts, owner.mtp_draft_count);
                drafts = owner.mtp_drafts;
                use_q = owner.mtp_drafts_spec_q;
                owner.mtp_draft_count = 0;
            } else {
                if (!check_memory("before serving MTP draft") || !offer_pictures()) return false;
                const bool drafted = mtp_->draft_step(slot, candidate, pos, greedy, biased, max_drafts,
                                                       drafts.data(), nd, use_q);
                withdraw_pictures();
                if (!drafted || nd < 0 || nd > max_drafts) orin_four_slot::failstop("serving MTP draft result");
            }
            // Never mix sampled target rows with deterministic/unknown proposal probabilities.
            if (!greedy && !use_q) nd = 0;
            if (nd) {
                const int width = nd + 1;
                std::array<int64_t, 4> win{}, out{};
                win[0] = candidate;
                for (int i = 0; i < nd; ++i) {
                    if (drafts[i] < 0 || drafts[i] >= vocab_) orin_four_slot::failstop("serving MTP draft token");
                    win[i + 1] = drafts[i];
                }
                Pool::Ticket ticket;
                if (pos != owner.history.size() || !check_memory("before serving MTP window") ||
                    !pool_.grow(owner.handle, pos + width, ticket)) return false;
                MapTransaction tx(pool_, ticket);
                tx.install(*views_[slot], pages(pos), staging_);
                if (!offer_pictures()) tx.fail("serving MTP picture hand-off");
                const bool verified = mtp_->verify_window(slot, *views_[slot], win.data(), width, pos, out.data(),
                                                           !greedy && use_q);
                withdraw_pictures();
                if (!verified) tx.fail("serving MTP verifier");
                for (int i = 0; i < width; ++i)
                    if (out[i] < 0 || out[i] >= vocab_) tx.fail("serving MTP verifier token");
                tx.finish();
                int accepted = 1;
                while (accepted < width && win[accepted] == out[accepted - 1]) ++accepted;
                std::array<std::string, 4> scores{};
                if (owner.logprobs_k >= 0) {
                    for (int i = 0; i < accepted; ++i)
                        if (!mtp_->read_row_logprob(slot, i, out[i], owner.logprobs_k, scores[i]) || scores[i].empty())
                            scores[i] = "nan";
                }
                if (!mtp_pending_.open(pos, win.data(), out.data(), width, owner.next_lp,
                                       owner.logprobs_k >= 0 ? scores.data() : nullptr))
                    orin_four_slot::failstop("serving MTP pending window");
                mtp_pending_spec_q_ = !greedy && use_q;
                ++mtp_windows_;
                mtp_proposed_ += static_cast<uint64_t>(nd);
                return emit_pending();
            }
        }
        if (mtp_) { ++mtp_fallback_; owner.mtp_draft_count = 0; }
        // grow_step computes the *following* token, so keep the candidate's own score across that step.
        if (owner.logprobs_k >= 0) orin_shared_serve::handoff_token_logprob(owner.next_lp, owner.emitted_lp);
        if (!grow_step(slot, candidate)) return false;
        token = candidate;
        return true;
    }
    // Called after finish_run commits any partially consumed window.
    bool draft_stats(uint64_t& proposed, uint64_t& accepted) const {
        if (!mtp_) return false;
        proposed = mtp_proposed_;
        accepted = mtp_accepted_;
        return true;
    }
    bool finish_run(uint32_t slot, uint64_t gen, uint32_t occupied) {
        if (!active(slot, gen)) return false;
        if (mtp_pending_.active()) {
            if (mtp_pending_.occupied() != occupied || !commit_pending(slot, false)) return false;
        }
        if (owners_[slot].history.size() != occupied ||
            pool_.cells(owners_[slot].handle) != occupied) return false;
        // What these cells hold from now on: the pictures this run put down, or, for a run that carried no picture,
        // the ones the reused prefix already held, with anything past the reused cells dropped.
        committed_[slot] = run_ledger(slot);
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
        // The frame configured one run, and that run is over: the lease names nothing for its next one.  The model
        // side's slot state is re-installed by the next run's preflight, from that lease, so nothing sampled leaks
        // into a later greedy run.
        auto& owner = owners_[slot];
        if (mtp_) {
            const double avg = mtp_proposed_ ? static_cast<double>(mtp_accepted_) / mtp_proposed_ : 0.0;
            std::fprintf(stderr, "strata: Orin serving mtp slot=%u generation=%llu windows=%llu proposed=%llu "
                                 "accepted=%llu avg_accept=%.3f fallback_1tok=%llu\n", slot,
                         (unsigned long long) gen, (unsigned long long) mtp_windows_,
                         (unsigned long long) mtp_proposed_, (unsigned long long) mtp_accepted_, avg,
                         (unsigned long long) mtp_fallback_);
            owner.mtp_draft_count = 0;
        }
        if (owner.sampling_named) {
            owner.sampling = greedy_serving_sampling();
            owner.sampling_named = false;
        }
        owner.logit_bias.clear();
        owner.logprobs_k = -1;
        owner.next_lp.clear();
        owner.emitted_lp.clear();
        end_run();
        return true;
    }
    bool cancel_generation(uint32_t slot, uint64_t gen) {
        if (!active(slot, gen)) return false;
        mtp_pending_.clear();
        owners_[slot].mtp_draft_count = 0;
        return drop(slot, gen);
    }
    bool shutdown_fence() {
        return !run_.pool && cudaDeviceSynchronize() == cudaSuccess && check_memory("serving shutdown fence");
    }
};

} // namespace strata::program::orin_shared_serve_cuda
