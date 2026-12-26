#!/usr/bin/env python3
"""Instantiate the production serving adapter with host-only map and model stand-ins.

Modes: page growth and recycling, two leases kept apart, capacity and prefix refusal, cancellation, shutdown, the
fail-stop a prefill or a step reports, per-lease sampling, and chat-turn checkpoints - including the two ways a
turn-boundary checkpoint can fail to be taken and the turn finishing anyway."""
from pathlib import Path
import subprocess
import tempfile

from host_cuda_stand_in import build

TEST = r'''
#include "strata/program/orin_shared_serve_cuda.hpp"
#include <cassert>
#include <cstdint>
#include <map>
#include <sstream>
#include <string>
#include <tuple>

using namespace strata::program::orin_shared_serve_cuda;
using strata::program::orin_shared_serve::pump;
using strata::program::orin_shared_serve::Status;

int main(int argc, char** argv) {
    const std::string mode = argc > 1 ? argv[1] : "none";
    const bool long_prompt = mode == "long";
    const bool turns = mode == "turn" || mode == "admit-skip";   // a chat-turn chain needs room for a dialogue
    const uint32_t logical = long_prompt ? 1040 : (turns ? 40u : 12u);
    Pool pool({long_prompt ? 2048u : (turns ? 64u : 16u), logical, 4});
    std::array<SessionState, 4> sessions{};
    std::array<SessionState*, 4> views{};
    std::array<std::array<strata::core::QsaState, 2>, 4> layers{};
    std::array<std::array<std::vector<int32_t>, 2>, 4> maps;
    std::array<uint32_t, 4> private_pos{};
    for (unsigned slot = 0; slot < 4; ++slot) {
        auto& s = sessions[slot];
        views[slot] = &s;
        s.qsa_alloc = layers[slot].size();
        s.qsa_states = layers[slot].data();
        for (unsigned l = 0; l < 2; ++l) {
            auto& q = layers[slot][l];
            maps[slot][l].assign(logical / 4, -1);
            q.page_table = maps[slot][l].data();
            q.n_pages = maps[slot][l].size();
            q.n_slots = pool.physical_page_count();
        }
    }
    auto reset = [&](unsigned slot, SessionState& s) {
        assert(&s == views[slot]);
        for (const auto& map : maps[slot]) for (auto page : map) assert(page == -1);
        private_pos[slot] = 0;
        return true;
    };
    auto touch = [&](unsigned slot, SessionState& s, uint32_t n, uint32_t pos) {
        assert(&s == views[slot] && private_pos[slot] == pos);
        for (uint32_t p = pos / 4; p <= (pos + n - 1) / 4; ++p)
            assert(maps[slot][0][p] >= 0 && maps[slot][0][p] == maps[slot][1][p]);
        private_pos[slot] += n;
    };
    std::vector<uint32_t> chunk_sizes;
    auto prefill = [&](unsigned slot, SessionState& s, const int64_t*, size_t count, uint32_t pos) {
        touch(slot, s, count, pos);
        chunk_sizes.push_back(count);
        return mode != "prefill-fail";
    };
    auto step = [&](unsigned slot, SessionState& s, int64_t token, uint32_t pos, int64_t& next) {
        touch(slot, s, 1, pos);
        next = token + slot + 1;
        if (mode == "step-fence") bad_fence = fake_fences + 1;
        return true;
    };
    auto memory = [](const char*) { return true; };
    std::vector<std::tuple<unsigned, uint32_t, uint32_t>> commits;
    auto witness = [&](unsigned slot, uint64_t gen, uint32_t old, uint32_t now, uint32_t, uint32_t pages) {
        assert(gen != 0 && old < now && now == private_pos[slot] && pages == pool.allocated_pages());
        commits.emplace_back(slot, old, now);
    };
    Adapter a(pool, views, reset, prefill, step, memory, witness);
    if (mode == "checkpoint") {
        std::array<std::map<uint32_t, int64_t>, 4> saved_states{};
        auto admit_checkpoint = [&](unsigned slot, const SessionState& s, uint32_t cells) {
            return &s == views[slot] && cells > 0;
        };
        auto save_checkpoint = [&](unsigned slot, const SessionState& s, const std::vector<int32_t>& ids,
                                   std::vector<uint8_t>& gdn, std::vector<uint8_t>& ple,
                                   std::vector<uint8_t>& tails, std::vector<uint8_t>& dead,
                                   std::vector<uint8_t>& block_pos) {
            if (&s != views[slot] || ids.empty() || private_pos[slot] != (uint32_t) ids.size()) return false;
            gdn = {1, 2, 3, 4};
            ple = {(uint8_t) ids.size()};
            tails = {5};
            dead = {6};
            block_pos = {7};
            saved_states[slot][ids.size()] = private_pos[slot];
            return true;
        };
        auto restore_checkpoint = [&](unsigned slot, SessionState& s, const std::vector<int32_t>& ids,
                                      const std::vector<uint8_t>& gdn, const std::vector<uint8_t>& ple,
                                      const std::vector<uint8_t>& tails, const std::vector<uint8_t>& dead,
                                      const std::vector<uint8_t>& block_pos, uint64_t page_receipt_bytes) {
            if (&s != views[slot] || ids.empty() || page_receipt_bytes != 4) return false;
            if (gdn.size() != 4 || ple.size() != 1 || tails.size() != 1 || dead.size() != 1 ||
                block_pos.size() != 1 || ple[0] != (uint8_t) ids.size()) return false;
            auto it = saved_states[slot].find((uint32_t) ids.size());
            if (it == saved_states[slot].end() || it->second != (int64_t) ids.size()) return false;
            private_pos[slot] = (uint32_t) ids.size();
            return true;
        };
        const ServingCheckpointConfig cfg{true, 100, 3, 1};
        assert(a.enable_checkpoints(cfg, admit_checkpoint, save_checkpoint, restore_checkpoint) &&
               a.checkpoints_enabled());
        uint64_t gen = 0, peer_gen = 0;
        uint32_t reused = 99, peer_reused = 99;
        Error error = Error::invalid_request, peer_error = Error::invalid_request;
        bool complete = false, peer_complete = false;
        int64_t token = -1, peer_token = -1;
        auto pre = [&](const std::string& text, unsigned max_new) {
            return a.preflight(0, gen, max_new, text, logical, 100, error, reused);
        };
        auto peer_pre = [&](const std::string& text, unsigned max_new) {
            return a.preflight(1, peer_gen, max_new, text, logical, 100, peer_error, peer_reused);
        };
        assert(a.create(0, gen) && a.create(1, peer_gen));
        assert(peer_pre("8,9", 1) && peer_reused == 0);
        assert(a.prefill_unit(1, peer_gen, "8,9", peer_complete) && !peer_complete && private_pos[1] == 1);
        assert(a.prefill_unit(1, peer_gen, "8,9", peer_complete) && peer_complete && private_pos[1] == 2);
        assert(a.decode(1, peer_gen, peer_token) && peer_token == 11 && private_pos[1] == 3);
        assert(a.finish_run(1, peer_gen, 3) && a.checkpoint_cells(1) == std::vector<uint32_t>({3}));
        assert(pre("1,2", 1) && reused == 0);
        assert(a.prefill_unit(0, gen, "1,2", complete) && !complete && private_pos[0] == 1);
        assert(a.prefill_unit(0, gen, "1,2", complete) && complete && private_pos[0] == 2);
        assert(a.decode(0, gen, token) && token == 3 && private_pos[0] == 3);
        assert(a.finish_run(0, gen, 3));
        assert(a.checkpoint_cells(0) == std::vector<uint32_t>({3}));
        assert(a.checkpoint_targets(0).empty());

        assert(pre("1,2,3", 3) && reused == 3);
        assert(a.decode(0, gen, token) && token == 4 && private_pos[0] == 4);
        assert(a.decode(0, gen, token) && token == 5 && private_pos[0] == 5);
        assert(a.decode(0, gen, token) && token == 6 && private_pos[0] == 6);
        assert(a.finish_run(0, gen, 6));
        assert(a.checkpoint_cells(0) == std::vector<uint32_t>({3}));
        assert(pool.allocated_pages() == 3);

        const auto peer_maps_before_restore = maps[1];
        const auto peer_pos_before_restore = private_pos[1];
        assert(pre("1,2,3,9", 1) && reused == 3);
        assert(a.prefill_unit(0, gen, "1,2,3,9", complete) && complete && private_pos[0] == 4);
        assert(maps[0][0][1] == -1 && maps[0][1][1] == -1);
        assert(maps[1] == peer_maps_before_restore && private_pos[1] == peer_pos_before_restore);
        assert(a.checkpoint_cells(1) == std::vector<uint32_t>({3}));
        assert(a.checkpoint_cells(0) == std::vector<uint32_t>({3}));
        assert(a.checkpoint_targets(0) == std::vector<int64_t>({3}));
        assert(pool.allocated_pages() == 2);
        assert(a.decode(0, gen, token) && token == 10 && private_pos[0] == 5);
        assert(a.finish_run(0, gen, 5));
        assert(a.checkpoint_cells(0) == std::vector<uint32_t>({3}));
        assert(a.checkpoint_targets(0) == std::vector<int64_t>({3}));
        assert(peer_pos_before_restore == private_pos[1] && maps[1] == peer_maps_before_restore);
        assert(pre("1,2,3,9,10", 1) && reused == 5);
        assert(a.decode(0, gen, token) && token == 11 && private_pos[0] == 6);
        assert(a.finish_run(0, gen, 6));
        assert(a.checkpoint_targets(0) == std::vector<int64_t>({3}));

        const auto before_maps = maps[0];
        const uint32_t before_allocated = pool.allocated_pages();
        const auto before_commits = commits.size();
        assert(!pre("1,2,8", 1) && error == Error::prefix);
        assert(maps[0] == before_maps && pool.allocated_pages() == before_allocated &&
               commits.size() == before_commits && private_pos[0] == 6);

        assert(pre("1,2,3,9,20", 1) && reused == 3);
        assert(a.cancel_generation(0, gen));
        assert(a.checkpoint_cells(0).empty() && a.checkpoint_targets(0).empty());
        assert(private_pos[0] == 0 && pool.allocated_pages() == 1 &&
               maps[1] == peer_maps_before_restore && private_pos[1] == peer_pos_before_restore);
        uint64_t new_gen = 0;
        assert(a.create(0, new_gen) && new_gen != gen);
        assert(a.checkpoint_cells(0).empty() && a.checkpoint_targets(0).empty());
        assert(!a.preflight(0, gen, 1, "1", logical, 100, error, reused) && error == Error::stale);
        assert(a.drop(0, new_gen) && a.drop(1, peer_gen));
        assert(a.shutdown_fence());
        return 0;
    }
    if (mode == "turn") {
        // Chat-turn checkpoints, driven the way the pump drives them.  248045 is the chat template's <|im_start|>,
        // the token that opens a turn, so the vocab in this case has to be one that can name it.
        const std::string head = std::to_string(248045);
        const int64_t words = 248100;
        std::array<std::map<uint32_t, int64_t>, 4> turn_states{};
        std::vector<uint32_t> asked_for;
        bool admit_ok = true, save_ok = true;
        auto admit_checkpoint = [&](unsigned slot, const SessionState& s, uint32_t cells) {
            asked_for.push_back(cells);
            return &s == views[slot] && cells > 0 && admit_ok;
        };
        auto save_checkpoint = [&](unsigned slot, const SessionState& s, const std::vector<int32_t>& ids,
                                   std::vector<uint8_t>& gdn, std::vector<uint8_t>& ple,
                                   std::vector<uint8_t>& tails, std::vector<uint8_t>& dead,
                                   std::vector<uint8_t>& block_pos) {
            if (!save_ok || &s != views[slot] || ids.empty() || private_pos[slot] != (uint32_t) ids.size()) return false;
            gdn = {1, 2, 3, 4};
            ple = {(uint8_t) ids.size()};
            tails = {5};
            dead = {6};
            block_pos = {7};
            turn_states[slot][ids.size()] = private_pos[slot];
            return true;
        };
        auto restore_checkpoint = [&](unsigned slot, const SessionState& s, const std::vector<int32_t>& ids,
                                      const std::vector<uint8_t>& gdn, const std::vector<uint8_t>& ple,
                                      const std::vector<uint8_t>& tails, const std::vector<uint8_t>& dead,
                                      const std::vector<uint8_t>& block_pos, uint64_t page_receipt_bytes) {
            // The receipt names the pool pages the owner gave back to reach this record: one id each.
            if (&s != views[slot] || ids.empty() || page_receipt_bytes % 4) return false;
            if (gdn.size() != 4 || ple.size() != 1 || tails.size() != 1 || dead.size() != 1 ||
                block_pos.size() != 1 || ple[0] != (uint8_t) ids.size()) return false;
            auto it = turn_states[slot].find((uint32_t) ids.size());
            if (it == turn_states[slot].end() || it->second != (int64_t) ids.size()) return false;
            private_pos[slot] = (uint32_t) ids.size();
            return true;
        };
        // interval=100 cells, min_target=1, and the turn token named: a reply tail is not worth a snapshot, a turn
        // boundary is.
        const ServingCheckpointConfig spaced{true, 100, 3, 1, 248045};
        assert(spaced.turn_token == 248045);
        assert(a.enable_checkpoints(spaced, admit_checkpoint, save_checkpoint, restore_checkpoint) &&
               a.checkpoints_enabled());
        uint64_t gen = 0;
        Error error = Error::invalid_request;
        uint32_t reused = 99;
        bool complete = false;
        int64_t token = -1;
        auto pre = [&](const std::string& text, unsigned max_new) {
            return a.preflight(0, gen, max_new, text, logical, words, error, reused);
        };
        assert(a.create(0, gen));

        // Turn 1.  The prompt's last cell is the turn header the model is asked to continue.  The chunk the adapter
        // runs stops there, and the record is taken at that cell - before one token of this turn's reply exists,
        // which is the whole point: the reply is the part the next turn re-renders.
        const std::string one = "1,2,3,4,5,6,7," + head;
        assert(pre(one, 2) && reused == 0);
        assert(a.prefill_unit(0, gen, one, complete) && !complete);
        assert(private_pos[0] == 7 && chunk_sizes.back() == 7);   // the chunk stopped at cell 7, the turn header
        assert(a.checkpoint_cells(0) == std::vector<uint32_t>({7}));
        assert(a.prefill_unit(0, gen, one, complete) && complete && private_pos[0] == 8);   // the last cell, by step
        assert(a.decode(0, gen, token) && private_pos[0] == 9);
        assert(a.decode(0, gen, token) && private_pos[0] == 10);
        assert(a.finish_run(0, gen, 10));
        assert(a.checkpoint_cells(0) == std::vector<uint32_t>({7}));   // the tail of this reply is not snapshotted
        assert(asked_for == std::vector<uint32_t>({7}));

        // Turn 2.  The client sends this conversation back with the reply re-rendered: a thinking answer arrives
        // stripped of its reasoning, so the cells the engine wrote at 8 and 9 are not the cells in this prompt.
        // The prefix the engine can reuse stops where the chain kept a record, not where the last run ended - and
        // the run continues from a record that names no next token, so a prompt cell still has to be read before
        // decode() is allowed to run.
        const std::string two = one + ",21,22,13,14," + head;
        assert(pre(two, 1) && reused == 7);
        assert(a.prefill_unit(0, gen, two, complete) && !complete);
        assert(private_pos[0] == 12 && chunk_sizes.back() == 5);   // restored to 7, read 8..12, stopped at cell 12
        assert(a.checkpoint_cells(0) == std::vector<uint32_t>({7, 12}));
        assert(a.prefill_unit(0, gen, two, complete) && complete && private_pos[0] == 13);
        assert(a.decode(0, gen, token) && private_pos[0] == 14);   // decode had a token to draw because step ran first
        assert(a.finish_run(0, gen, 14));
        assert(a.checkpoint_cells(0) == std::vector<uint32_t>({7, 12}));

        // Turn 3.  The model side cannot afford this one: the checkpoint is skipped, said out loud, and the turn
        // finishes anyway.  What it costs is reuse depth - the next turn reads from 12 instead of 15.
        const std::string three = two + ",31,32," + head;
        admit_ok = false;
        assert(pre(three, 1) && reused == 12);
        assert(a.prefill_unit(0, gen, three, complete) && !complete);
        assert(private_pos[0] == 15 && chunk_sizes.back() == 3);
        assert(a.checkpoint_cells(0) == std::vector<uint32_t>({7, 12}));   // nothing was saved, and nothing moved
        assert(asked_for == std::vector<uint32_t>({7, 12, 15}));
        admit_ok = true;
        assert(a.prefill_unit(0, gen, three, complete) && complete && private_pos[0] == 16);
        assert(a.decode(0, gen, token) && private_pos[0] == 17);
        assert(a.finish_run(0, gen, 17));
        assert(a.checkpoint_cells(0) == std::vector<uint32_t>({7, 12}));

        // Turn 4.  A save the model side agreed to and then could not perform is the same story: reported, and the
        // turn it was asked for goes on with the cells it had already committed.
        const std::string four = three + ",41,42,43,44," + head;
        save_ok = false;
        assert(pre(four, 1) && reused == 12);
        assert(a.prefill_unit(0, gen, four, complete) && !complete);
        assert(private_pos[0] == 20 && chunk_sizes.back() == 8);   // restored to 12, read 13..19, stopped with 20 cells
        assert(a.checkpoint_cells(0) == std::vector<uint32_t>({7, 12}));
        save_ok = true;
        assert(a.prefill_unit(0, gen, four, complete) && complete && private_pos[0] == 21);
        assert(a.decode(0, gen, token) && private_pos[0] == 22);
        assert(a.finish_run(0, gen, 22));
        assert(a.checkpoint_cells(0) == std::vector<uint32_t>({7, 12}));
        assert(asked_for == std::vector<uint32_t>({7, 12, 15, 20}));
        assert(pool.allocated_pages() == 6);   // pages(22): this conversation's own cells, nothing else
        assert(a.drop(0, gen) && pool.allocated_pages() == 0 && a.shutdown_fence());
        return 0;
    }
    if (mode == "admit-skip") {
        // The same rule for the checkpoint a completed run asks for, with no turn boundary in the chain at all
        // (turn_token < 0): the chain snapshots on its interval, and neither a snapshot the model side will not pay
        // for nor one it agreed to and could not perform is a reason to lose the reply that just finished.
        std::array<std::map<uint32_t, int64_t>, 4> states{};
        unsigned refusals = 0;
        bool save_ok = true;   // flipped to stand in for a save the model side agreed to and could not perform
        auto admit_checkpoint = [&](unsigned slot, const SessionState& s, uint32_t cells) {
            if (&s != views[slot] || cells == 0) return false;
            if (refusals) { --refusals; return false; }
            return true;
        };
        auto save_checkpoint = [&](unsigned slot, const SessionState& s, const std::vector<int32_t>& ids,
                                   std::vector<uint8_t>& gdn, std::vector<uint8_t>& ple,
                                   std::vector<uint8_t>& tails, std::vector<uint8_t>& dead,
                                   std::vector<uint8_t>& block_pos) {
            if (!save_ok || &s != views[slot] || ids.empty() || private_pos[slot] != (uint32_t) ids.size()) return false;
            gdn = {1, 2, 3, 4};
            ple = {(uint8_t) ids.size()};
            tails = {5};
            dead = {6};
            block_pos = {7};
            states[slot][ids.size()] = private_pos[slot];
            return true;
        };
        auto restore_checkpoint = [&](unsigned, const SessionState&, const std::vector<int32_t>&, const std::vector<uint8_t>&,
                                      const std::vector<uint8_t>&, const std::vector<uint8_t>&, const std::vector<uint8_t>&,
                                      const std::vector<uint8_t>&, uint64_t) { return false; };
        const ServingCheckpointConfig spaced{true, 1, 3, 1, -1};   // interval 1 cell, no turn boundary
        assert(spaced.turn_token == -1);
        assert(a.enable_checkpoints(spaced, admit_checkpoint, save_checkpoint, restore_checkpoint));
        uint64_t gen = 0;
        Error error = Error::invalid_request;
        uint32_t reused = 99;
        bool complete = false;
        int64_t token = -1;
        auto pre = [&](const std::string& text, unsigned max_new) {
            return a.preflight(0, gen, max_new, text, logical, 100, error, reused);
        };
        assert(a.create(0, gen));
        refusals = 1;
        assert(pre("1,2,3", 1) && reused == 0);
        assert(a.prefill_unit(0, gen, "1,2,3", complete) && !complete && private_pos[0] == 2);
        assert(chunk_sizes.back() == 2);   // turn_token < 0: no boundary, the ordinary chunk rule
        assert(a.prefill_unit(0, gen, "1,2,3", complete) && complete && private_pos[0] == 3);
        assert(a.decode(0, gen, token) && private_pos[0] == 4);
        assert(a.finish_run(0, gen, 4));   // the save was refused, and the run finished
        assert(a.checkpoint_cells(0).empty());
        assert(refusals == 0);
        assert(pre("1,2,3,4", 1) && reused == 4);   // the engine's own reply continued, as it always has
        assert(a.decode(0, gen, token) && private_pos[0] == 5);
        assert(a.finish_run(0, gen, 5));
        assert(a.checkpoint_cells(0) == std::vector<uint32_t>({5}));   // the ordinary path still saves

        // The same rule for a save the model side agreed to and then could not perform: it is said, and the turn it
        // was asked for stands with the record it already had.
        save_ok = false;
        assert(pre("1,2,3,4,5,6", 1) && reused == 5);
        bool third = false;
        // One prompt cell is past what the lease already holds, so this run reads it - the unit that reads the last
        // prompt cell is the one that leaves a next token behind for decode().
        assert(a.prefill_unit(0, gen, "1,2,3,4,5,6", third) && third && private_pos[0] == 6);
        assert(a.decode(0, gen, token) && private_pos[0] == 7);
        assert(a.finish_run(0, gen, 7));   // the save failed, and the reply is intact
        assert(a.checkpoint_cells(0) == std::vector<uint32_t>({5}));
        save_ok = true;
        assert(a.drop(0, gen) && pool.allocated_pages() == 0 && a.shutdown_fence());
        return 0;
    }
    if (mode == "wire") {
        std::istringstream input("S_NEW 0\nS_RUN 0 1 1 1,2\nS_NEXT 0 1\nS_NEXT 0 1\nS_NEXT 0 1\nS_CANCEL 0 1\nS_NEW 0\nS_QUIT\n");
        std::ostringstream output;
        assert(pump(input, output, a, logical, 100, 512) == Status::quit);
        assert(output.str().find("S_T 0 1 3\nS_CANCELLED 0 1\nS_NEW 0 2\nS_BYE\n") != std::string::npos);
        assert(output.str().find("S_DONE") == std::string::npos && pool.allocated_pages() == 0);
        return 0;
    }
    if (mode == "sampling") {
        // What the model side saw.  A frame belongs to one lease's next run: the run's admission installs it, and no
        // other lease's run can pick it up.
        struct Install { unsigned slot; uint64_t generation; uint32_t prompt_cells; bool greedy;
                         int penalty_last_n; uint64_t seed; uint64_t counter; bool gumbel; bool logit_bias;
                         float temperature; int top_k; int min_keep; };
        std::vector<Install> installed;
        bool have_penalty_window = true, install_ok = true;
        auto configure = [&](unsigned slot, uint64_t generation, uint32_t run_prompt_cells,
                              const strata::kernels::SamplerParams& p) {
            if (p.penalty_last_n > 0 && !have_penalty_window) return false;
            if (!install_ok) return false;
            installed.push_back({slot, generation, run_prompt_cells, p.greedy, p.penalty_last_n, p.seed, p.counter,
                                 p.gumbel, p.logit_bias != nullptr, p.temperature, p.top_k, p.min_keep});
            return true;
        };
        const auto greedy = strata::program::orin_shared_serve::greedy_serving_sampling();
        strata::kernels::SamplerParams sp = greedy;
        sp.temperature = 0.7f; sp.top_k = 40; sp.top_p = 0.9f; sp.min_p = 0.05f; sp.min_keep = 2;
        sp.penalty_last_n = 64; sp.penalty_repeat = 1.1f; sp.penalty_freq = -0.2f; sp.seed = 7;
        sp.greedy = false; sp.counter = 99; sp.gumbel = true; sp.logit_bias = reinterpret_cast<const float*>(1);
        uint64_t g0 = 0, g1 = 0;
        std::string reply;
        Error e = Error::stale;
        uint32_t reused = 99;
        auto pre = [&](unsigned s, uint64_t gen, const std::string& text, unsigned max_new) {
            return a.preflight(s, gen, max_new, text, logical, 100, e, reused);
        };
        bool complete = false;
        int64_t token = -1;
        auto run_to_end = [&](unsigned slot, uint64_t gen, const std::string& text, unsigned max_new, uint32_t from) {
            // The same shape the pump drives: prefill from the reused cells to the last prompt cell, then one decode
            // per requested token, then finish.
            const uint32_t cells = (uint32_t) std::count(text.begin(), text.end(), ',') + 1;
            for (uint32_t unit = from; unit < cells; ++unit)
                if (!a.prefill_unit(slot, gen, text, complete)) return false;
            for (unsigned i = 0; i < max_new; ++i)
                if (!a.decode(slot, gen, token)) return false;
            return a.finish_run(slot, gen, cells + max_new);
        };
        assert(a.create(0, g0) && a.create(1, g1));
        // The lane is closed until the model side opens it: the frame is refused, and nothing was installed.
        assert(!a.sampling_enabled());
        assert(!a.enable_sampling(nullptr));
        assert(!a.apply_sampling(0, g0, greedy, e, reply) && e == Error::invalid_request);
        assert(!a.apply_sampling(9, g0, greedy, e, reply) && e == Error::invalid_request);
        assert(installed.empty());
        assert(a.enable_sampling(configure) && a.sampling_enabled());
        assert(!a.enable_sampling(configure));   // once, and only while no run is active
        // A frame for a lease that does not exist is stale, not a new configuration.
        assert(!a.apply_sampling(0, g0 + 1, greedy, e, reply) && e == Error::stale);
        assert(!a.apply_sampling(2, g0, greedy, e, reply) && e == Error::stale);
        assert(installed.empty());
        // A penalty the model side cannot supply is refused here, before any run starts: sample_tokens exits the
        // process if penalty_last_n > 0 reaches it with no history (sampler.cu:1410-1415).
        have_penalty_window = false;
        assert(!a.apply_sampling(0, g0, sp, e, reply) && e == Error::invalid_request);
        assert(installed.empty());
        have_penalty_window = true;
        assert(a.apply_sampling(0, g0, sp, e, reply) && reply == "S_CFG 0 " + std::to_string(g0));
        assert(installed.size() == 1);
        // The frame cannot smuggle in what the wire cannot name.
        // The frame names the parameters for a run that has not been admitted yet; it carries no prompt.
        assert(installed[0].generation == g0 && installed[0].prompt_cells == 0);
        assert(installed[0].slot == 0 && !installed[0].greedy && installed[0].penalty_last_n == 64 &&
               installed[0].seed == 7 && installed[0].counter == 0 && !installed[0].gumbel &&
               !installed[0].logit_bias && installed[0].top_k == 40 && installed[0].min_keep == 2);
        // Out-of-range fields, restated where they become model state.
        strata::kernels::SamplerParams broken = greedy;
        broken.temperature = -0.1f;
        assert(!a.apply_sampling(0, g0, broken, e, reply) && e == Error::invalid_request);
        broken = greedy; broken.penalty_last_n = -1;
        assert(!a.apply_sampling(0, g0, broken, e, reply) && e == Error::invalid_request);
        broken = greedy; broken.penalty_last_n = 4097;
        assert(!a.apply_sampling(0, g0, broken, e, reply) && e == Error::invalid_request);
        broken = greedy; broken.top_p = 1.5f;
        assert(!a.apply_sampling(0, g0, broken, e, reply) && e == Error::invalid_request);
        broken = greedy; broken.min_p = -0.5f;
        assert(!a.apply_sampling(0, g0, broken, e, reply) && e == Error::invalid_request);
        broken = greedy; broken.min_keep = 0;
        assert(!a.apply_sampling(0, g0, broken, e, reply) && e == Error::invalid_request);
        broken = greedy; broken.min_keep = 65;
        assert(!a.apply_sampling(0, g0, broken, e, reply) && e == Error::invalid_request);
        assert(installed.size() == 1);
        // A lease that named nothing draws greedy even while another lease's frame stands.
        assert(pre(1, g1, "10,11", 1) && reused == 0);
        assert(installed.size() == 2 && installed[1].slot == 1 && installed[1].prompt_cells == 2 &&
               installed[1].generation == g1 && installed[1].prompt_cells == 2 && installed[1].greedy &&
               installed[1].penalty_last_n == 0 && installed[1].seed == 0);
        assert(run_to_end(1, g1, "10,11", 1, reused) && private_pos[1] == 3);
        // If the model side cannot install the parameters at all, the run is refused before it starts: the lease's
        // cells and the pool are exactly what they were.
        const uint32_t pages_before = pool.allocated_pages();
        const auto maps0_before = maps[0];
        install_ok = false;
        assert(!pre(0, g0, "1,2", 1) && e == Error::invalid_request);
        install_ok = true;
        assert(maps[0] == maps0_before && pool.allocated_pages() == pages_before && installed.size() == 2);
        // The run this lease's frame named installs the parameters that frame named.
        assert(pre(0, g0, "1,2", 1) && reused == 0);
        assert(installed.size() == 3 && installed[2].slot == 0 && installed[2].prompt_cells == 2 &&
               !installed[2].greedy && installed[2].temperature == 0.7f && installed[2].penalty_last_n == 64);
        assert(!a.apply_sampling(0, g0, greedy, e, reply) && e == Error::invalid_request);  // a run is in flight
        assert(run_to_end(0, g0, "1,2", 1, reused) && private_pos[0] == 3);
        // The frame configured that run and nothing after it.
        assert(pre(0, g0, "1,2,3", 1) && reused == 3);
        assert(installed.back().slot == 0 && installed.back().prompt_cells == 3 && installed.back().greedy &&
               installed.back().penalty_last_n == 0);
        assert(run_to_end(0, g0, "1,2,3", 1, reused));
        // A frame named mid-run is refused; naming one before a run, then cancelling that run, leaves the lease
        // greedy, and a fresh lease on the same slot starts greedy too.
        assert(a.apply_sampling(0, g0, sp, e, reply));
        assert(installed.back().slot == 0 && !installed.back().greedy && installed.back().penalty_last_n == 64);
        assert(pre(0, g0, "1,2,3,4", 1) && reused == 4);
        assert(a.cancel_generation(0, g0));
        uint64_t g0b = 0;
        assert(a.create(0, g0b) && g0b != g0);
        assert(pre(0, g0b, "1", 1) && reused == 0);
        assert(installed.back().slot == 0 && installed.back().greedy && installed.back().penalty_last_n == 0);
        assert(run_to_end(0, g0b, "1", 1, reused));
        // drop clears it too: a lease dropped with a frame named comes back greedy on a new generation.
        assert(a.apply_sampling(0, g0b, sp, e, reply));
        assert(a.drop(0, g0b));
        uint64_t g0c = 0;
        assert(a.create(0, g0c) && g0c != g0b);
        assert(pre(0, g0c, "1", 1) && reused == 0);
        assert(installed.back().greedy && installed.back().penalty_last_n == 0);
        assert(a.drop(0, g0c) && a.drop(1, g1) && a.shutdown_fence());
        return 0;
    }
    if (mode == "sampling-wire") {
        // The wire end of the same rule: one S_CFG reply per frame, and every other frame of the run - including
        // the run right after it - exactly as the greedy lane has always answered them.
        struct Install { unsigned slot; uint64_t generation; uint32_t prompt_cells; bool greedy;
                         int penalty_last_n; float temperature; };
        std::vector<Install> installed;
        bool have_penalty_window = true;
        auto configure = [&](unsigned slot, uint64_t generation, uint32_t run_prompt_cells,
                              const strata::kernels::SamplerParams& p) {
            if (p.penalty_last_n > 0 && !have_penalty_window) return false;
            installed.push_back({slot, generation, run_prompt_cells, p.greedy, p.penalty_last_n, p.temperature});
            return true;
        };
        assert(a.enable_sampling(configure) && a.sampling_enabled());
        std::istringstream greedy_in("S_NEW 1\nS_RUN 1 1 1 1,2\nS_NEXT 1 1\nS_NEXT 1 1\nS_NEXT 1 1\n"
                                     "S_FINISH 1 1\nS_QUIT\n");
        std::ostringstream greedy_out;
        assert(pump(greedy_in, greedy_out, a, logical, 100, 512) == Status::quit);
        assert(greedy_out.str() == "S_READY 1 4 1048576 262144\nS_NEW 1 1\nS_ACCEPT 1 1\nS_POLL 1 1\nS_POLL 1 1\n"
                                   "S_POLL 1 1\nS_T 1 1 4\nS_DONE 1 1 2 0 1 3\nS_BYE\n");
        assert(installed.size() == 1 && installed[0].slot == 1 && installed[0].prompt_cells == 2 &&
               installed[0].greedy && installed[0].penalty_last_n == 0);
        std::istringstream sampled_in("S_NEW 2\nS_CFG 2 1 7 0.7 40 0.9 0.05 2 0 1 0 0\nS_RUN 2 1 1 1,2\n"
                                      "S_NEXT 2 1\nS_NEXT 2 1\nS_NEXT 2 1\nS_FINISH 2 1\n"
                                      "S_RUN 2 1 1 1,2,5\nS_NEXT 2 1\nS_FINISH 2 1\nS_QUIT\n");
        std::ostringstream sampled_out;
        assert(pump(sampled_in, sampled_out, a, logical, 100, 512) == Status::quit);
        // One extra frame: the S_CFG reply.  The two runs around it answer with the frames they always did - the
        // second run of the same lease is greedy again because the frame configured the first run only.
        assert(sampled_out.str() == "S_READY 1 4 1048576 262144\nS_NEW 2 1\nS_CFG 2 1\nS_ACCEPT 2 1\nS_POLL 2 1\n"
                                    "S_POLL 2 1\nS_POLL 2 1\nS_T 2 1 5\nS_DONE 2 1 2 0 1 3\nS_ACCEPT 2 1\n"
                                    "S_POLL 2 1\nS_T 2 1 8\nS_DONE 2 1 3 3 1 4\nS_BYE\n");
        // The frame carries no prompt; each run's admission carries its own.
        assert(installed.size() == 4 && installed[0].prompt_cells == 2 && installed[1].prompt_cells == 0 &&
               installed[2].prompt_cells == 2 && installed[3].prompt_cells == 3 &&
               !installed[1].greedy && installed[1].temperature == 0.7f && installed[1].penalty_last_n == 0 &&
               !installed[2].greedy && installed[2].temperature == 0.7f &&
               installed[3].greedy && installed[3].penalty_last_n == 0);
        // A penalty the model side cannot supply is refused on its own frame, and no run starts.
        have_penalty_window = false;
        std::istringstream penalty_in("S_NEW 3\nS_CFG 3 1 7 0 40 1 0 1 64 1.3 0 0\nS_QUIT\n");
        std::ostringstream penalty_out;
        assert(pump(penalty_in, penalty_out, a, logical, 100, 512) == Status::quit);
        assert(penalty_out.str() == "S_READY 1 4 1048576 262144\nS_NEW 3 1\nS_ERR invalid_request\nS_BYE\n");
        assert(installed.size() == 4);
        return 0;
    }
    uint64_t one = 0, two = 0;
    uint32_t reused = 99;
    Error error = Error::invalid_request;
    bool complete = false;
    int64_t token = -1;
    auto pre = [&](unsigned s, uint64_t gen, const std::string& text, unsigned max_new) {
        return a.preflight(s, gen, max_new, text, logical, 100, error, reused);
    };
    assert(a.create(0, one) && a.create(1, two));
    if (long_prompt) {
        std::string text = "1";
        for (unsigned i = 0; i < 1026; ++i) text += ",1";
        assert(pre(0, one, text, 2) && reused == 0 && pool.allocated_pages() == 0);
        assert(a.prefill_unit(0, one, text, complete) && !complete && private_pos[0] == 1024 && pool.allocated_pages() == 256);
        assert(a.cancel_generation(0, one) && pool.allocated_pages() == 0);
        assert(!pre(0, one, text, 2) && error == Error::stale);
        uint64_t recycled = 0;
        assert(a.create(0, recycled) && recycled != one);
        assert(pre(0, recycled, text, 2) && reused == 0);
        assert(a.prefill_unit(0, recycled, text, complete) && !complete);
        assert(a.prefill_unit(0, recycled, text, complete) && !complete && private_pos[0] == 1026);
        assert(a.prefill_unit(0, recycled, text, complete) && complete && private_pos[0] == 1027);
        assert(a.decode(0, recycled, token) && token == 2 && private_pos[0] == 1028);
        assert(a.finish_run(0, recycled, 1028));
        assert(chunk_sizes == std::vector<uint32_t>({1024, 1024, 2}));
        return 0;
    }
    assert(pre(0, one, "1,2,3,4,5", 2) && reused == 0 && pool.allocated_pages() == 0);
    assert(a.prefill_unit(0, one, {}, complete) && !complete && private_pos[0] == 4 && pool.allocated_pages() == 1);
    assert(a.prefill_unit(0, one, {}, complete) && complete && private_pos[0] == 5 && pool.allocated_pages() == 2);
    assert(a.decode(0, one, token) && token == 6);
    assert(a.finish_run(0, one, 6));
    const auto snapshot = maps[0];
    assert(pre(1, two, "10,11,12", 1) && reused == 0);
    assert(a.prefill_unit(1, two, {}, complete) && !complete);
    assert(a.prefill_unit(1, two, {}, complete) && complete);
    assert(a.decode(1, two, token) && token == 14 && a.finish_run(1, two, 4));
    assert(pool.allocated_pages() == 3 && maps[0] == snapshot && maps[1][0][0] != snapshot[0][0]);
    const auto peer = maps[1];
    const auto n_commits = commits.size();
    assert(!pre(1, two, "10,11,12,14", 5) && error == Error::capacity);
    assert(!pre(0, one, "1,2,3,4,5,7", 1) && error == Error::prefix);
    assert(!pre(0, one, "1,2,3,4,5,6,100", 1) && error == Error::invalid_request);
    assert(maps[0] == snapshot && maps[1] == peer && commits.size() == n_commits && pool.allocated_pages() == 3);
    assert(pre(0, one, "1,2,3,4,5,6", 2) && reused == 6);
    assert(a.decode(0, one, token) && token == 7 && a.cancel_generation(0, one));
    assert(private_pos[0] == 0 && maps[1] == peer && private_pos[1] == 4 && pool.allocated_pages() == 1);
    assert(pre(1, two, "10,11,12,14", 5) && reused == 4);
    assert(a.decode(1, two, token) && token == 16);
    assert(a.finish_run(1, two, 5));
    assert(a.drop(1, two) && pool.allocated_pages() == 0 && a.shutdown_fence());
}
'''


def main():
    with tempfile.TemporaryDirectory(prefix='orin-serving-adapter-') as scratch:
        binary = build({'probe.cpp': TEST}, Path(scratch), 'probe.cpp')
        for mode in ('none', 'long', 'wire'):
            subprocess.run([binary, mode], check=True, timeout=10)
        sampling = subprocess.run([binary, 'sampling'], capture_output=True, text=True, timeout=10)
        assert sampling.returncode == 0, (sampling.stdout, sampling.stderr)
        assert sampling.stderr.count('Orin serving sampling set slot=0') == 3, sampling.stderr
        assert ('greedy=0 temperature=0.7 top_k=40 top_p=0.9 min_p=0.05 min_keep=2 penalty_last_n=64 '
                'penalty_repeat=1.1 penalty_freq=-0.2 penalty_present=0 seed=7') in sampling.stderr, sampling.stderr
        assert sampling.stderr.count('started without --orin-shared-sampling') == 1, sampling.stderr
        assert sampling.stderr.count('Orin serving sampling refused:') == 2, sampling.stderr
        assert sampling.stderr.count('a run is active on slot 0') == 1, sampling.stderr
        assert sampling.stderr.count('Orin serving sampling refused for slot=0') == 1, sampling.stderr
        assert 'could not be installed for slot=0 generation=' in sampling.stderr, sampling.stderr
        wire = subprocess.run([binary, 'sampling-wire'], capture_output=True, text=True, timeout=10)
        assert wire.returncode == 0, (wire.stdout, wire.stderr)
        assert wire.stderr.count('Orin serving sampling set slot=2') == 1, wire.stderr
        assert 'Orin serving sampling refused for slot=3' in wire.stderr, wire.stderr
        checkpoint = subprocess.run([binary, 'checkpoint'], capture_output=True, text=True, timeout=10)
        assert checkpoint.returncode == 0, (checkpoint.stdout, checkpoint.stderr)
        assert ('freed_pages=1 recycled_pages=1' in checkpoint.stderr and
                'original_cells=6 reused_cells=3 target_pages=1 freed_pages=1' in checkpoint.stderr and
                'targets=1 target0=3 target1=0 observed=1 repeats=0' in checkpoint.stderr), checkpoint.stderr
        turn = subprocess.run([binary, 'turn'], capture_output=True, text=True, timeout=10)
        assert turn.returncode == 0, (turn.stdout, turn.stderr)
        # Two turn-boundary records were taken, three later turns resumed from one, and the two saves this run could
        # not afford were said out loud instead of ending the turns they were asked for.
        assert turn.stderr.count('Orin serving checkpoint saved ') == 2, turn.stderr
        assert turn.stderr.count('turn_boundary=1') == 2, turn.stderr
        assert turn.stderr.count('Orin serving checkpoint restored ') == 3, turn.stderr
        assert 'checkpoint skipped at the turn boundary slot=0 generation=1 cells=15' in turn.stderr, turn.stderr
        assert 'cells=20 was not saved' in turn.stderr, turn.stderr
        assert turn.stderr.count('Orin serving checkpoint policy ') == 4, turn.stderr
        admit = subprocess.run([binary, 'admit-skip'], capture_output=True, text=True, timeout=10)
        assert admit.returncode == 0, (admit.stdout, admit.stderr)
        assert 'Orin serving checkpoint skipped slot=0 generation=1 cells=4' in admit.stderr, admit.stderr
        assert 'checkpoint saved slot=0 generation=1 cells=5 pages=2' in admit.stderr, admit.stderr
        # A completed run's save that the model side could not perform is the one failure this mode adds, and it is
        # the only "not saved" line the mode prints: the turn it was asked for finished all the same.
        assert 'cells=7 was not saved' in admit.stderr, admit.stderr
        assert admit.stderr.count('was not saved') == 1, admit.stderr
        assert 'turn_boundary' not in admit.stderr, admit.stderr
        for mode, reason in (('prefill-fail', 'serving prefill result'), ('step-fence', 'map completion fence')):
            result = subprocess.run([binary, mode], capture_output=True, text=True, timeout=10)
            assert result.returncode == 1 and reason in result.stderr, (mode, result.returncode, result.stderr)
    print('Orin serving adapter host stand-in: growth, isolation, capacity, cancellation, shutdown, per-lease '
          'sampling, chat-turn checkpoint boundaries, and a refused checkpoint that the turn survives passed')


if __name__ == '__main__':
    main()
