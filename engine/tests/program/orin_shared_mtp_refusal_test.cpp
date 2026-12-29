// Replays the first sampled-MTP serving transaction against a backend that refuses at one named boundary, and checks
// that the batch pump reports which boundary stopped the lane instead of one generic line.  Candidate 4cfe0055 failed
// on the Orin this way: the batch was accepted, the wire asked for the first prompt unit, and the engine fail-stopped
// there with no verifier row ever run.  The engine said only "invalid or incomplete sampled-MTP serving transaction".
#include "strata/program/orin_shared_mtp_batch.hpp"

#include <array>
#include <cstdint>
#include <iostream>
#include <sstream>
#include <string>
#include <vector>

namespace {

using namespace strata::program::orin_shared_mtp_batch;

// One owner, accepted prompt of three tokens, output limit three.  `stop` chooses which backend call refuses;
// `bad_slot` makes a wave name an owner the lane never accepted.
struct Backend {
    enum class Stop { none, prefill_unit, decode_wave } stop = Stop::none;
    bool bad_slot = false;
    int prefill_units = 0;
    int waves = 0;
    int fences = 0;
    std::array<uint32_t, 4> produced{};
    uint32_t prompt_tokens = 3;

    bool create(uint32_t slot, uint64_t& out) {
        if (slot >= 4) return false;
        out = 7;
        return true;
    }
    bool drop(uint32_t, uint64_t) { return true; }
    bool preflight_batch(const std::vector<Request>& requests, uint32_t capacity, int64_t vocab, Error&,
                         std::array<uint32_t, 4>& reused_out) {
        reused_out.fill(0);
        return requests.size() == 1 && requests[0].prompt_tokens == prompt_tokens && capacity == 262144 &&
               vocab == 128;
    }
    bool prefill_batch_unit(bool& ready) {
        ++prefill_units;
        if (stop == Stop::prefill_unit) return false;
        ready = true;                      // three prompt tokens fit one unit
        return true;
    }
    bool decode_batch_wave(std::vector<WaveOutput>& out) {
        ++waves;
        if (stop == Stop::decode_wave) return false;
        const uint32_t slot = bad_slot ? 1 : 0;
        produced[slot] += 1;
        WaveOutput item;
        item.slot = slot;
        item.generation = 7;
        item.tokens = {(int32_t) (20 + produced[slot])};
        item.prompt_tokens = prompt_tokens;
        item.reused = 0;
        item.produced = produced[slot];
        item.occupied = prompt_tokens + produced[slot];
        item.done = produced[slot] == 3;   // the third wave reaches the output limit
        out.push_back(item);
        return true;
    }
    bool finish_run(uint32_t, uint64_t, uint32_t) { return true; }
    bool cancel_generation(uint32_t, uint64_t) { return true; }
    bool finish_batch() { return true; }
    bool shutdown_fence() { ++fences; return true; }
};

const char* new_frame = "S_NEW 0\n";
const char* batch_frame = "S_BATCH 1 0:7:3:10:0.8:20:1:0:1:0:1:0:0:10,11,12\n";

int failures = 0;
void check(bool ok, const char* what) {
    if (!ok) {
        std::cerr << "FAIL: " << what << '\n';
        ++failures;
    }
}

void run(Backend& backend, Refusal& refusal, Status& status, std::string& output, int next_batches) {
    std::string input = std::string(new_frame) + batch_frame;
    for (int i = 0; i < next_batches; ++i) input += "S_NEXT_BATCH\n";
    std::istringstream stream(input);
    std::ostringstream wire;
    status = pump(stream, wire, backend, 262144, 128, 1u << 20, &refusal);
    output = wire.str();
}

bool names(const Refusal& refusal, const char* boundary) {
    return refusal.boundary != nullptr && refusal.boundary == std::string(boundary);
}

} // namespace

int main() {
    // 1. The healthy transaction: prompt unit, then waves, then a clean end.  No boundary is named.
    {
        Backend backend{};
        Refusal refusal{};
        Status status{};
        std::string output;
        run(backend, refusal, status, output, 4);
        check(refusal.boundary == nullptr, "a healthy run names no boundary");
        check(output.find("S_READY 2 4 1048576 262144") == 0, "the handshake names the four-slot geometry");
        check(output.find("S_ACCEPT_BATCH 1 0:7:3:0") != std::string::npos, "the batch is accepted");
        check(output.find("S_PREFILLED_BATCH") != std::string::npos, "the prompt completion frame is emitted");
        check(backend.prefill_units == 1, "one prompt unit fills the accepted prompt");
        check(backend.waves == 3, "the lane reached a verifier wave for each output token");
        check(output.find("S_DONE 0 7 3 0 3 6") != std::string::npos, "the owner completes with its occupancy");
    }

    // 2. The refusal the board saw: the prompt unit refuses.
    {
        Backend backend{};
        backend.stop = Backend::Stop::prefill_unit;
        Refusal refusal{};
        Status status{};
        std::string output;
        run(backend, refusal, status, output, 4);
        check(status == Status::fatal, "a refused prompt unit stops the lane");
        check(names(refusal, "pump: prefill unit refusal"), "the named boundary is the prompt unit");
        check(backend.prefill_units == 1, "the pump reached the prompt unit that refused");
        check(backend.waves == 0, "no verifier row runs after a refused prompt unit");
        check(output.find("S_PREFILLED_BATCH") == std::string::npos, "a refused prompt must not claim completion");
        check(backend.fences == 0, "the pump leaves the owner fence to the serving caller, which fences after it returns");
    }

    // 3. A wave refuses after the prompt completed.
    {
        Backend backend{};
        backend.stop = Backend::Stop::decode_wave;
        Refusal refusal{};
        Status status{};
        std::string output;
        run(backend, refusal, status, output, 4);
        check(status == Status::fatal, "a refused wave stops the lane");
        check(names(refusal, "pump: decode wave refusal"), "the named boundary is the verifier wave");
        check(output.find("S_PREFILLED_BATCH") != std::string::npos, "the prompt completion is still reported");
        check(output.find("S_T ") == std::string::npos, "no token is claimed for a refused wave");
    }

    // 4. A frame the batch protocol does not know names its own boundary.
    {
        std::istringstream input(std::string(new_frame) + batch_frame + "S_WAT\n");
        std::ostringstream wire;
        Backend backend{};
        Refusal refusal{};
        const Status status = pump(input, wire, backend, 262144, 128, 1u << 20, &refusal);
        check(status == Status::fatal, "an unknown frame stops the lane");
        check(names(refusal, "pump: control frame outside the batch protocol"), "the named boundary is the frame itself");
    }

    // 5. A wave naming an owner the lane never accepted names its boundary before any token frame is written.
    {
        Backend backend{};
        backend.bad_slot = true;
        Refusal refusal{};
        Status status{};
        std::string output;
        run(backend, refusal, status, output, 2);
        check(status == Status::fatal, "a wave for an unknown owner stops the lane");
        check(names(refusal, "pump: wave names an owner that is not live"), "the named boundary is the unknown owner");
        check(output.find("S_T 1 ") == std::string::npos, "no token is emitted for an owner the lane never accepted");
    }

    if (failures != 0) {
        std::cerr << "sampled-MTP refusal boundary test: " << failures << " failures\n";
        return 1;
    }
    std::cout << "sampled-MTP refusal boundary test: pass\n";
    return 0;
}
