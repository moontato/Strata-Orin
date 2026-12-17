#!/usr/bin/env python3
"""Instantiate the production serving adapter with host-only map and model stand-ins."""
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
    const uint32_t logical = long_prompt ? 1040 : 12;
    Pool pool({long_prompt ? 2048u : 16u, logical, 4});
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
    if (mode == "wire") {
        std::istringstream input("S_NEW 0\nS_RUN 0 1 1 1,2\nS_NEXT 0 1\nS_NEXT 0 1\nS_NEXT 0 1\nS_CANCEL 0 1\nS_NEW 0\nS_QUIT\n");
        std::ostringstream output;
        assert(pump(input, output, a, logical, 100, 512) == Status::quit);
        assert(output.str().find("S_T 0 1 3\nS_CANCELLED 0 1\nS_NEW 0 2\nS_BYE\n") != std::string::npos);
        assert(output.str().find("S_DONE") == std::string::npos && pool.allocated_pages() == 0);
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
        checkpoint = subprocess.run([binary, 'checkpoint'], capture_output=True, text=True, timeout=10)
        assert checkpoint.returncode == 0, (checkpoint.stdout, checkpoint.stderr)
        assert ('freed_pages=1 recycled_pages=1' in checkpoint.stderr and
                'original_cells=6 reused_cells=3 target_pages=1 freed_pages=1' in checkpoint.stderr and
                'targets=1 target0=3 target1=0 observed=1 repeats=0' in checkpoint.stderr), checkpoint.stderr
        for mode, reason in (('prefill-fail', 'serving prefill result'), ('step-fence', 'map completion fence')):
            result = subprocess.run([binary, mode], capture_output=True, text=True, timeout=10)
            assert result.returncode == 1 and reason in result.stderr, (mode, result.returncode, result.stderr)
    print('Orin serving adapter host stand-in: growth, isolation, capacity, cancellation, shutdown, and fail-stop passed')


if __name__ == '__main__':
    main()
