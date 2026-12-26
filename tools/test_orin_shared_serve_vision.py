#!/usr/bin/env python3
"""Pictures on the Orin shared serving lane: attach, plan, rotary hand-off, identity, and checkpoint reuse.

The production adapter runs here with the host stand-ins the serving tests already use (map, model, memory) plus a
real directory of SVE1 picture files.  Nothing about the model's numerics is claimed: what is checked is which cells
are a picture, which rotary coordinates those cells get, and which reuse a changed picture blocks."""
from pathlib import Path
import shutil
import struct
import subprocess
import tempfile

from host_cuda_stand_in import build

TEST = r'''
#include "strata/program/orin_shared_serve_cuda.hpp"
#include <cassert>
#include <cstdint>
#include <cstdio>
#include <fstream>
#include <sstream>
#include <cstring>
#include <string>
#include <vector>

using namespace strata::program::orin_shared_serve_cuda;
using strata::program::orin_shared_serve::Error;
namespace vision = strata::program::orin_shared_vision;

namespace {
const int64_t kPad = vision::kImagePadToken;
const uint32_t kWidth = 4;
const uint32_t kCells = 64;

std::vector<int64_t> prompt_with(uint32_t cells) {              // 3 text, `cells` picture cells, 5 text
    std::vector<int64_t> ids = {11, 12, 13};
    for (uint32_t j = 0; j < cells; ++j) ids.push_back(kPad);
    for (uint32_t j = 0; j < 5; ++j) ids.push_back(20 + (int64_t) j);
    return ids;
}

std::string csv_of(const std::vector<int64_t>& ids) {
    std::string out;
    for (size_t i = 0; i < ids.size(); ++i) { if (i) out += ','; out += std::to_string(ids[i]); }
    return out;
}

// What the model callbacks saw of one unit: the cells whose embedding was replaced, and the owner's table.
struct Seen {
    std::vector<int64_t> embedded;      // the cells the rows were offered for
    std::vector<int32_t> table;         // (t, h, w) per cell, in cell order
    uint32_t row_cells = 0;             // how wide the row table was: every prompt cell, text ones included
    uint32_t table_cells = 0;
    uint32_t units_with_pictures = 0;
    uint32_t units_without_pictures = 0;
};
Seen seen;

std::vector<int64_t> read_handoff_cells(const vision::Handoff& handoff) {
    std::vector<int64_t> cells;                       // the cells whose embedding the hand-off replaces
    for (uint32_t cell = 0; cell < handoff.row_cells; ++cell)
        if (handoff.rows[cell]) cells.push_back((int64_t) cell);
    return cells;
}
} // namespace

int main(int argc, char** argv) {
    const std::string mode = argc > 1 ? argv[1] : "attach";
    const std::string dir = argc > 2 ? argv[2] : "";
    Pool pool({4u * kCells, kCells, 4});   // four owners, each its own 64-cell share
    std::array<SessionState, 4> sessions{};
    std::array<SessionState*, 4> views{};
    std::array<std::array<strata::core::QsaState, 2>, 4> layers{};
    std::array<std::array<std::vector<int32_t>, 2>, 4> maps;
    std::vector<std::vector<int32_t>> private_pos(4, std::vector<int32_t>(kCells, -1));
    for (unsigned slot = 0; slot < 4; ++slot) {
        auto& s = sessions[slot];
        views[slot] = &s;
        s.qsa_alloc = layers[slot].size();
        s.qsa_states = layers[slot].data();
        for (unsigned l = 0; l < 2; ++l) {
            auto& q = layers[slot][l];
            maps[slot][l].assign(kCells / 4, -1);
            q.page_table = maps[slot][l].data();
            q.n_pages = maps[slot][l].size();
            q.n_slots = pool.physical_page_count();
        }
    }
    vision::Handoff handoff;     // the model side's view of the pictures of the unit about to run

    auto reset = [&](unsigned slot, SessionState& s) { return &s == views[slot]; };
    auto prefill = [&](unsigned slot, SessionState& s, const int64_t* tokens, size_t count, uint32_t pos) {
        (void) tokens; (void) count; (void) pos; (void) slot; (void) s;
        if (handoff.rows || handoff.table) {
            ++seen.units_with_pictures;
            const auto cells = read_handoff_cells(handoff);
            for (const auto cell : cells) seen.embedded.push_back(cell);
            seen.table.assign(handoff.table, handoff.table + handoff.table_cells * 3);
            seen.table_cells = handoff.table_cells;
            seen.row_cells = handoff.row_cells;
        } else {
            ++seen.units_without_pictures;
        }
        return true;
    };
    auto step = [&](unsigned slot, SessionState& s, int64_t token, uint32_t pos, int64_t& next) {
        (void) slot; (void) pos; (void) s;
        if (handoff.table) ++seen.units_with_pictures; else ++seen.units_without_pictures;
        next = token + 1;
        return true;
    };
    auto memory = [](const char*, uint64_t) { return true; };
    auto witness = [&](unsigned, uint64_t, uint32_t old, uint32_t now, uint32_t, uint32_t) { (void) old; (void) now; };

    auto make_adapter = [&](const std::string& pictures_dir) {
        return Adapter<decltype(reset), decltype(prefill), decltype(step), decltype(memory), decltype(witness)>(
            pool, views, reset, prefill, step, memory, witness, std::vector<int32_t>{},
            {pictures_dir, (int32_t) kWidth, &handoff});
    };
    auto a = make_adapter(mode == "no-picture-dir" ? "" : dir);
    using Lane = decltype(a);

    std::vector<int64_t> decoded;   // what the last run produced, so the next request can replay it
    auto run = [&](Lane& lane, unsigned slot, uint64_t gen, const std::vector<int64_t>& ids, uint32_t max_new,
                   Error& error, uint32_t& reused) -> bool {
        decoded.clear();
        if (!lane.preflight(slot, gen, max_new, csv_of(ids), kCells, 256000, error, reused)) {
            std::fprintf(stderr, "stage: preflight refused (%s)\n", strata::program::orin_shared_serve::error_name(error));
            return false;
        }
        bool completed = false;
        while (!completed) if (!lane.prefill_unit(slot, gen, {}, completed)) {
            std::fprintf(stderr, "stage: prefill unit refused\n");
            return false;
        }
        for (uint32_t j = 0; j < max_new; ++j) {
            int64_t token = -1;
            if (!lane.decode(slot, gen, token)) { std::fprintf(stderr, "stage: decode refused\n"); return false; }
            decoded.push_back(token);
        }
        if (!lane.finish_run(slot, gen, (uint32_t) ids.size() + max_new)) {
            std::fprintf(stderr, "stage: finish refused\n");
            return false;
        }
        return true;
    };

    Error error = Error::invalid_request;
    uint32_t reused = 0;
    std::string reply;
    uint64_t gen = 0;

    if (mode == "no-picture-dir") {
        assert(!a.attach_images(0, 1, 1, "0123456789abcdef:4:6", error, reply));   // no lease yet: stale
        assert(a.create(0, gen) && gen);
        assert(!a.attach_images(0, gen, 1, "0123456789abcdef:4:6", error, reply) && error == Error::invalid_request);
        assert(run(a, 0, gen, {11, 12, 13, 14}, 3, error, reused) && reused == 0);
        assert(seen.units_with_pictures == 0 && seen.units_without_pictures > 0);
        std::printf("no picture directory: S_IMG refused, and every unit stayed in the text-only lane\n");
        return 0;
    }
    assert(a.create(0, gen) && gen);

    if (mode == "attach") {
        assert(!a.attach_images(0, gen, 1, "../escape:4:6", error, reply) && error == Error::invalid_request);
        assert(!a.attach_images(0, gen, 1, "0123456789abcdef:6:4", error, reply) && error == Error::invalid_request);
        assert(!a.attach_images(0, gen, 1, "0123456789abcdeg:4:6", error, reply) && error == Error::invalid_request);
        assert(a.attach_images(0, gen, 1, "0123456789abcdef:4:6", error, reply) &&
               reply == "S_IMG 0 " + std::to_string(gen) + " 1");
        assert(!run(a, 0, gen, {11, 12, 13}, 2, error, reused) && error == Error::invalid_request);  // no pad cells
        const std::vector<int64_t> ids = prompt_with(24);
        assert(run(a, 0, gen, ids, 2, error, reused) && reused == 0);
        assert(seen.embedded.size() == 24 && seen.embedded.front() == 3 && seen.embedded.back() == 26);
        assert(seen.table_cells >= 29);
        // The row table is as wide as the prompt, exactly like Prefill::embd_rows: text cells hold a null entry,
        // so the model side can hand the same array to a prefill unit without reindexing it.
        assert(seen.row_cells == ids.size());
        // The nx=4, ny=6 grid starts at cell 3: cell (y, x) gets t=3, h=3+y, w=3+x, and the text after it resumes at
        // 3 + max(4, 6) = 9.
        auto coord = [&](uint32_t cell, int which) { return seen.table[3 * cell + which]; };
        assert(coord(3, 0) == 3 && coord(3, 1) == 3 && coord(3, 2) == 3);                                   // y=0, x=0
        assert(coord(4, 0) == 3 && coord(4, 1) == 3 && coord(4, 2) == 4);                                   // y=0, x=1
        assert(coord(26, 0) == 3 && coord(26, 1) == 8 && coord(26, 2) == 6);                                // y=5, x=3
        assert(coord(27, 0) == 9 && coord(27, 1) == 9 && coord(27, 2) == 9);                                // text cell
        // A picture with no placeholder run behind it, and placeholder cells no attached picture covers, are both
        // refused by the same rule.
        assert(!run(a, 0, gen, {5, 6, kPad, kPad, 7}, 2, error, reused) && error == Error::invalid_request);
        assert(!run(a, 0, gen, {5, 6, 7, 8}, 2, error, reused) && error == Error::invalid_request);
        std::printf("attach: file and grid checked; %zu cells embedded; the owner's (t, h, w) table handed over for "
                    "%u cells\n", seen.embedded.size(), seen.table_cells);
        return 0;
    }
    if (mode == "reuse") {
        assert(a.attach_images(0, gen, 1, "0123456789abcdef:4:6", error, reply));
        const std::vector<int64_t> ids = prompt_with(24);
        assert(run(a, 0, gen, ids, 4, error, reused) && reused == 0);
        const uint32_t committed = (uint32_t) ids.size() + 4;      // the cells the first run left committed
        std::vector<int64_t> replay = ids;                          // the same lease continues: prompt replay first
        for (const auto token : decoded) replay.push_back(token);
        seen.embedded.clear();
        assert(a.attach_images(0, gen, 1, "0123456789abcdef:4:6", error, reply));
        std::vector<int64_t> longer = replay;
        longer.push_back(77);
        assert(run(a, 0, gen, longer, 2, error, reused) && reused == committed);
        assert(seen.embedded.empty());        // the picture behind the reused cells is not embedded again
        // Same placeholder ids, same grid, different bytes: a different picture, so the committed prefix is not
        // reused across it.
        std::ofstream replacement(dir + "/0123456789abcdef.sve1", std::ios::binary);
        const int32_t header[5] = {(int32_t) vision::kRecordMagic, 24, 4, 6, (int32_t) kWidth};
        replacement.write(reinterpret_cast<const char*>(header), sizeof header);
        for (uint32_t j = 0; j < 24 * kWidth; ++j) { const float value = mode == "checkpoint" ? 60.5f + j : 7.5f + j; replacement.write((char*) &value, 4); }
        replacement.close();
        assert(a.attach_images(0, gen, 1, "0123456789abcdef:4:6", error, reply));
        assert(!run(a, 0, gen, ids, 4, error, reused) && error == Error::prefix);
        // The same new picture on a lease that never held one is accepted, and its cells are embedded.
        uint64_t other = 0;
        assert(a.create(1, other) && other);
        seen.embedded.clear();
        assert(a.attach_images(1, other, 1, "0123456789abcdef:4:6", error, reply));
        assert(run(a, 1, other, ids, 4, error, reused) && reused == 0);
        assert(seen.embedded.size() == 24);
        std::printf("reuse: an unchanged picture reuses %u cells and re-embeds none; a changed one blocks reuse\n",
                    committed);
        return 0;
    }
    if (mode == "checkpoint") {
        auto admit = [&](unsigned slot, const SessionState& s, uint32_t cells) { return &s == views[slot] && cells; };
        auto save = [&](unsigned, const SessionState&, const std::vector<int32_t>&, std::vector<uint8_t>& gdn,
                        std::vector<uint8_t>& ple, std::vector<uint8_t>& tails, std::vector<uint8_t>& dead,
                        std::vector<uint8_t>& block) {
            gdn.assign(8, 1); ple.assign(4, 2); tails.assign(4, 3); dead.assign(1, 4); block.assign(4, 5);
            return true;
        };
        auto restore = [&](unsigned, SessionState&, const std::vector<int32_t>&, const std::vector<uint8_t>&,
                           const std::vector<uint8_t>&, const std::vector<uint8_t>&, const std::vector<uint8_t>&,
                           const std::vector<uint8_t>&, uint64_t) { return true; };
        ServingCheckpointConfig config;
        config.enabled = true; config.interval = 4; config.slots = 3; config.min_target = 8;
        assert(a.enable_checkpoints(config, admit, save, restore));
        assert(a.attach_images(0, gen, 1, "0123456789abcdef:4:6", error, reply));

        // Run 1 puts the picture down: cells 3..26 are the 4x6 grid, and the run ends past it.
        const std::vector<int64_t> ids = prompt_with(24);
        assert(run(a, 0, gen, ids, 4, error, reused) && reused == 0);
        std::vector<int64_t> first_run = ids;
        for (const auto token : decoded) first_run.push_back(token);          // the lease's whole history
        assert(first_run.size() == ids.size() + 4);
        for (const uint32_t target : a.checkpoint_cells(0))
            assert(target <= 3 || target >= 27);                             // no record ends inside the picture

        // Run 2 replays that history and continues: a record is taken at the new end as well.
        std::vector<int64_t> grown = first_run;
        for (int j = 0; j < 6; ++j) grown.push_back(40 + j);
        assert(run(a, 0, gen, grown, 2, error, reused) && reused == first_run.size());
        assert(a.checkpoint_cells(0).size() >= 2);

        // Run 3 shares the record's cells and then diverges: the record over the unchanged picture restores.
        std::vector<int64_t> edited = first_run;                              // identical through the record
        edited.push_back(99);                                                 // and different after it
        assert(run(a, 0, gen, edited, 2, error, reused));
        assert(reused == (uint32_t) ids.size() + 4);                          // the record ends past the picture

        // Run 4 replays the restored history and continues.  Its plan re-declares the same picture, and the
        // ledger keeps one entry for it: a picture recorded twice would not match the plan's single picture and
        // this reuse would be refused.
        std::vector<int64_t> restored = edited;
        for (const auto token : decoded) restored.push_back(token);
        assert(restored.size() == edited.size() + 2);
        std::vector<int64_t> again = restored;
        for (int j = 0; j < 3; ++j) again.push_back(50 + j);
        assert(run(a, 0, gen, again, 2, error, reused) && reused == restored.size());

        // Same placeholder ids, same grid, different bytes: the record covering that picture may not be reused.
        std::ofstream replacement(dir + "/0123456789abcdef.sve1", std::ios::binary);
        const int32_t header[5] = {(int32_t) vision::kRecordMagic, 24, 4, 6, (int32_t) kWidth};
        replacement.write(reinterpret_cast<const char*>(header), sizeof header);
        for (uint32_t j = 0; j < 24 * kWidth; ++j) { const float value = mode == "checkpoint" ? 60.5f + j : 7.5f + j; replacement.write((char*) &value, 4); }
        replacement.close();
        assert(a.attach_images(0, gen, 1, "0123456789abcdef:4:6", error, reply));
        // The record over that picture is not reusable and nothing shallower exists, so the request is refused the
        // same way a prefix the lease cannot reuse is refused on the text-only path.
        assert(!run(a, 0, gen, edited, 2, error, reused) && error == Error::prefix);
        std::printf("checkpoint: the record over an unchanged picture restores %u cells past the picture; a changed "
                    "picture blocks that reuse and the request is refused\n", (unsigned) ids.size() + 4);
        return 0;
    }
    if (mode == "turn-picture") {
        // The turn-boundary rule against a picture.  A boundary that would fall inside an image span is not a
        // boundary: half a picture's cells are not a prefix anything could restore.  Naming the placeholder token as
        // the chain's turn token is how this is forced on purpose - in a chat template the token that opens a turn
        // is text and never an image cell - because it is the only way to make that guard speak.
        auto admit = [&](unsigned slot, const SessionState& s, uint32_t cells) { return &s == views[slot] && cells; };
        auto save = [&](unsigned, const SessionState&, const std::vector<int32_t>&, std::vector<uint8_t>& gdn,
                        std::vector<uint8_t>& ple, std::vector<uint8_t>& tails, std::vector<uint8_t>& dead,
                        std::vector<uint8_t>& block) {
            gdn.assign(8, 1); ple.assign(4, 2); tails.assign(4, 3); dead.assign(1, 4); block.assign(4, 5);
            return true;
        };
        auto restore = [&](unsigned, SessionState&, const std::vector<int32_t>&, const std::vector<uint8_t>&,
                           const std::vector<uint8_t>&, const std::vector<uint8_t>&, const std::vector<uint8_t>&,
                           const std::vector<uint8_t>&, uint64_t) { return true; };
        ServingCheckpointConfig config;
        config.enabled = true; config.interval = 4; config.slots = 3; config.min_target = 8;
        config.turn_token = kPad;                       // so the boundary lands inside the picture, deliberately
        assert(a.enable_checkpoints(config, admit, save, restore));
        assert(a.attach_images(0, gen, 1, "0123456789abcdef:4:6", error, reply));

        // Cells 3..26 are the 4x6 grid, and 26 is the last cell the boundary search can pick: strictly inside the
        // span the run put down, so no record is taken there.
        const std::vector<int64_t> ids = prompt_with(24);
        assert(run(a, 0, gen, ids, 2, error, reused) && reused == 0);
        for (const uint32_t target : a.checkpoint_cells(0))
            assert(target <= 3 || target >= 27);                          // nothing this run saved ends inside it
        assert(!a.checkpoint_cells(0).empty());                          // the run's own tail record stands
        std::printf("turn boundary: a boundary named inside the picture saved no record, and the turn finished "
                    "with %zu record(s) that do not end inside it\n", a.checkpoint_cells(0).size());
        return 0;
    }
    if (mode == "clear") {
        // A picture claim belongs to the run it was named for.  Every request whose prompt carries placeholder
        // cells has to name its picture; count zero takes a claim back.
        const std::vector<int64_t> ids = prompt_with(24);
        assert(a.attach_images(0, gen, 1, "0123456789abcdef:4:6", error, reply));
        assert(run(a, 0, gen, ids, 3, error, reused) && reused == 0);
        std::vector<int64_t> history = ids;
        for (const auto token : decoded) history.push_back(token);
        // The claim the run used is still named and the prompt still carries the placeholder cells, so the same
        // picture is reused: the committed cells behind it are not embedded again.
        seen.embedded.clear();
        std::vector<int64_t> grown = history;
        grown.push_back(77);
        assert(run(a, 0, gen, grown, 2, error, reused) && reused == (uint32_t) history.size());
        assert(seen.embedded.empty());
        std::vector<int64_t> second = grown;
        for (const auto token : decoded) second.push_back(token);      // the lease's committed history now
        // Count zero takes the claim back.  The same continuation now carries placeholder cells with no picture
        // named behind them, and the lane refuses it by name instead of guessing what they hold.
        assert(a.attach_images(0, gen, 0, "", error, reply) && reply == "S_IMG 0 " + std::to_string(gen) + " 0");
        assert(!run(a, 0, gen, second, 2, error, reused) && error == Error::invalid_request);
        // Naming the same unchanged picture again brings the claim back, and the run reuses the whole committed
        // history - the picture's cells included - without embedding it a second time.
        assert(a.attach_images(0, gen, 1, "0123456789abcdef:4:6", error, reply));
        seen.embedded.clear();
        std::vector<int64_t> third = second;
        third.push_back(78);
        assert(run(a, 0, gen, third, 2, error, reused) && reused == (uint32_t) second.size());
        assert(seen.embedded.empty());
        // A lease that named pictures it never used is not stuck with them: clearing the claim lets its next
        // request run the text-only lane unchanged.
        uint64_t other = 0;
        assert(a.create(1, other) && other);
        assert(a.attach_images(1, other, 1, "0123456789abcdef:4:6", error, reply));
        assert(!run(a, 1, other, {11, 12, 13}, 2, error, reused) && error == Error::invalid_request);
        assert(a.attach_images(1, other, 0, "", error, reply));
        seen.embedded.clear();
        assert(run(a, 1, other, {11, 12, 13, 14}, 2, error, reused) && reused == 0);
        assert(seen.embedded.empty());
        std::printf("clear: count 0 takes a picture claim back; placeholder cells without a claim are refused by "
                    "name; re-naming the same picture reuses %zu committed cells\n", second.size());
        return 0;
    }
    return 2;
}
'''


def write_fixture(directory: Path, name: str, rows: int, nx: int, ny: int, width: int, base: float) -> None:
    header = struct.pack("<5i", 0x31455653, rows, nx, ny, width)
    body = b"".join(struct.pack("<f", base + j) for j in range(rows * width))
    (directory / f"{name}.sve1").write_bytes(header + body)


CASES = ("attach", "reuse", "checkpoint", "clear")


def main() -> None:
    scratch = Path(tempfile.mkdtemp(prefix="orin-serving-vision-"))
    try:
        binary = build({"probe.cpp": TEST}, scratch, "probe.cpp")
        for mode in CASES:
            # Each mode gets its own picture directory: a mode that rewrites a file must not leak into the next.
            pictures = scratch / mode
            pictures.mkdir()
            write_fixture(pictures, "0123456789abcdef", 24, 4, 6, 4, 1.0)
            write_fixture(pictures, "fedcba9876543210", 24, 4, 6, 4, 9.0)
            subprocess.run([str(binary), mode, str(pictures)], check=True)
        subprocess.run([str(binary), "no-picture-dir", str(scratch / "attach")], check=True)
        boundary = scratch / "turn-picture"
        boundary.mkdir()
        write_fixture(boundary, "0123456789abcdef", 24, 4, 6, 4, 1.0)
        turn = subprocess.run([str(binary), 'turn-picture', str(boundary)], capture_output=True, text=True, timeout=30)
        assert turn.returncode == 0, (turn.stdout, turn.stderr)
        # The boundary inside the picture was refused out loud, and no record was saved at a boundary at all.
        assert 'falls inside a picture' in turn.stderr, turn.stderr
        assert 'turn_boundary' not in turn.stderr, turn.stderr
        print("Orin serving picture lane host stand-in: attach, rotary hand-off, identity, reuse cutoff, "
              "attachment clearing, checkpoint blocking, and a turn boundary named inside a picture passed")
    finally:
        shutil.rmtree(scratch, ignore_errors=True)


if __name__ == "__main__":
    main()
