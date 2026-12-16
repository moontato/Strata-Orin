// Serialized execution adapter; the caller owns model and CUDA resources.
#pragma once

#include "strata/program/orin_four_slot_cuda.hpp"
#include "strata/program/orin_shared_serve.hpp"
#include <algorithm>
#include <array>
#include <stdexcept>
#include <string_view>
#include <utility>
#include <vector>

namespace strata::program::orin_shared_serve_cuda {
using orin_four_slot::MapTransaction;
using orin_four_slot::Pool;
using orin_four_slot::SessionState;
using orin_shared_serve::Error;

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
    uint32_t limit_ = 0;
    int64_t vocab_ = 0;
    static constexpr uint32_t chunk_ = 1024;

    static uint32_t pages(uint32_t cells) {
        return cells / Pool::block_cells + (cells % Pool::block_cells != 0);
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
    bool grow_step(uint32_t slot, int64_t token) {
        auto& owner = owners_[slot];
        const uint32_t pos = pool_.cells(owner.handle);
        Pool::Ticket ticket;
        if (pos != owner.history.size() || !memory_("before serving step") ||
            !pool_.grow(owner.handle, pos + 1, ticket)) return false;
        MapTransaction tx(pool_, ticket);
        const auto nonidentity = tx.install(*views_[slot], pages(pos), staging_);
        int64_t next = -1;
        if (!step_(slot, *views_[slot], token, pos, next) || next < 0 || next >= vocab_)
            tx.fail("serving step result");
        tx.finish();
        owner.history.push_back(token);
        owner.next = next;
        witness_(slot, owner.handle.generation, pos, pos + 1, nonidentity, pool_.allocated_pages());
        return memory_("after serving step");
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

    bool create(uint32_t slot, uint64_t& gen) {
        Pool::Ticket ticket;
        Pool::Handle handle;
        if (run_.pool || slot >= owners_.size() || !memory_("before serving create") ||
            !pool_.acquire(slot, 0, ticket, handle)) return false;
        MapTransaction tx(pool_, ticket);
        clear_slot(slot, tx);
        tx.finish();
        auto& owner = owners_[slot];
        owner.handle = handle;
        owner.history.clear();
        owner.next = -1;
        gen = handle.generation;
        return true;
    }
    bool drop(uint32_t slot, uint64_t gen) {
        if ((run_.pool && !active(slot, gen)) || !live(slot, gen) || !memory_("before serving drop")) return false;
        auto& owner = owners_[slot];
        Pool::Ticket ticket;
        if (!pool_.release(owner.handle, ticket)) return false;
        MapTransaction tx(pool_, ticket);
        clear_slot(slot, tx);
        tx.finish();
        owner.handle = {};
        owner.history.clear();
        owner.next = -1;
        end_run();
        return true;
    }
    bool preflight(uint32_t slot, uint64_t gen, uint32_t max_new, std::string_view csv,
                   uint32_t capacity, int64_t vocab, Error& error, uint32_t& reused) {
        if (run_.pool || pool_.poisoned() || !memory_("serving preflight"))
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
        if (prompt_.size() < current || !std::equal(owner.history.begin(), owner.history.end(), prompt_.begin())) {
            error = Error::prefix; return false;
        }
        const uint64_t target = uint64_t(prompt_.size()) + max_new;
        if (target > capacity || target > pool_.geometry().per_slot ||
            pages(static_cast<uint32_t>(target)) - pages(current) > pool_.free_pages()) {
            error = Error::capacity; return false;
        }
        // With one active request no other owner can acquire pages between this
        // rounded preflight and its bounded growth transactions.
        reused = current;
        limit_ = static_cast<uint32_t>(target);
        vocab_ = vocab;
        run_ = owner.handle;
        return true;
    }
    bool prefill_unit(uint32_t slot, uint64_t gen, std::string_view, bool& completed) {
        if (!active(slot, gen)) return false;
        auto& owner = owners_[slot];
        const uint32_t pos = pool_.cells(owner.handle);
        const uint32_t length = static_cast<uint32_t>(prompt_.size());
        if (pos != owner.history.size() || pos >= length) return false;
        completed = pos == length - 1;
        if (completed) return grow_step(slot, prompt_.back());
        const uint32_t end = pos + std::min(chunk_, length - 1 - pos);
        Pool::Ticket ticket;
        if (!memory_("before serving prefill") || !pool_.grow(owner.handle, end, ticket)) return false;
        MapTransaction tx(pool_, ticket);
        const auto nonidentity = tx.install(*views_[slot], pages(pos), staging_);
        if (!prefill_(slot, *views_[slot], prompt_.data() + pos, end - pos, pos)) tx.fail("serving prefill result");
        tx.finish();
        owner.history.insert(owner.history.end(), prompt_.begin() + pos, prompt_.begin() + end);
        witness_(slot, gen, pos, end, nonidentity, pool_.allocated_pages());
        return memory_("after serving prefill");
    }
    bool decode(uint32_t slot, uint64_t gen, int64_t& token) {
        if (!active(slot, gen)) return false;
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
        end_run();
        return true;
    }
    bool cancel_generation(uint32_t slot, uint64_t gen) { return active(slot, gen) && drop(slot, gen); }
    bool shutdown_fence() {
        return !run_.pool && cudaDeviceSynchronize() == cudaSuccess && memory_("serving shutdown fence");
    }
};

} // namespace strata::program::orin_shared_serve_cuda
