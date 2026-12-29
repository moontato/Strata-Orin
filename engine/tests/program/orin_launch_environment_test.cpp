// The closed Orin profile's own environment rule, exercised with the environment the sampled-MTP harness really starts
// the engine with.  No CUDA, no GPU, no engine: this is the guard `generate.cpp` runs before any model byte is read.
//
// Candidate 79925a4fc91 reached the Orin board with a parity diagnostic that set STRATA_MTP_WITNESS=1 in the engine's
// environment - and the engine answered, in both sessions, with one line and exit 2:
//
//     strata: Orin shared serving refuses environment variable STRATA_MTP_WITNESS
//
// That answer came from `orin_two_owner::environment_entry_allowed`, the closed profile's reject-every-STRATA_* rule,
// which the sampled-MTP lane shares with the serial serving lane and the two-owner and four-slot probes.  The witness is
// the lane's own opt-in measurement, printed by `orin_shared_mtp_cuda.hpp` when it reads that variable at adapter
// construction, so the variable had to be admitted where it is read - and nowhere else, and only in the values the lane
// understands.  A harness that sets a variable the launch refuses is a broken transfer, and the failure looks like an
// engine that never printed its window, which is exactly how the board's log read.
//
// The launch environment below is the dict `terminal/serve/server_parts/orin_shared_bootstrap.py::engine_environment`
// builds (PATH, LC_ALL, HOME, the three STRATA_* values the closed profile requires, and LD_LIBRARY_PATH when library
// directories are given), plus the one line `parity_probe.py` adds for the witness.  The names and values are pinned in
// both languages by tools/check_orin_sampled_mtp_launch_environment.py, which refuses a launcher that sets something the
// profile would reject.
#include "strata/program/orin_two_owner_probe.hpp"

#include <cstdio>
#include <string>
#include <vector>

namespace {

using strata::program::orin_two_owner::environment_entry_allowed;

int failures = 0;
int checked = 0;

void expect(bool ok, const std::string& entry, bool lane, const std::string& why) {
    ++checked;
    const bool admitted = environment_entry_allowed(std::string_view(entry), lane);
    if (admitted != ok) {
        ++failures;
        std::printf("  want %-8s got %-8s  %s  (sampled-MTP lane=%d)  %s\n",
                    ok ? "admit" : "refuse", admitted ? "admit" : "refuse", entry.c_str(), lane ? 1 : 0, why.c_str());
    }
}

// The environment the sampled-MTP harnesses really pass to the engine.  `engine_environment()` builds the first seven
// entries; the parity diagnostic adds the last one, and the qualification gate does not.
const std::vector<std::string> kSampledMtpLaunch = {
    "PATH=/usr/bin:/bin",
    "LC_ALL=C",
    "HOME=/mnt/ssd/mtp-validation-79925a4-20261220T084114Z/evidence/home",
    "STRATA_MEM_ADMIT=strict",
    "STRATA_PREFILL_CPU_SHARE=0",
    "STRATA_MEM_RESERVE_GIB=8",
    "LD_LIBRARY_PATH=/usr/local/cuda-13.2/targets/sbsa-linux/lib",
    "STRATA_MTP_WITNESS=1",
};

// What the same launcher produces for the qualification gate and for the serial shared-KV serving lane: the identical
// environment with no witness line.
const std::vector<std::string> kGateLaunch = {
    "PATH=/usr/bin:/bin",
    "LC_ALL=C",
    "HOME=/mnt/ssd/mtp-validation-79925a4-20261220T084114Z/evidence/home",
    "STRATA_MEM_ADMIT=strict",
    "STRATA_PREFILL_CPU_SHARE=0",
    "STRATA_MEM_RESERVE_GIB=8",
    "LD_LIBRARY_PATH=/usr/local/cuda-13.2/targets/sbsa-linux/lib",
};

void run(const char* title, const std::vector<std::string>& launch, bool lane) {
    std::printf("%s (%d entries)\n", title, static_cast<int>(launch.size()));
    for (const auto& entry : launch) {
        // Everything the closed profile requires is admitted on every lane; the witness is admitted only where it is read.
        const bool witness = entry.rfind("STRATA_MTP_WITNESS=", 0) == 0;
        expect(witness ? lane : true, entry, lane, witness ? "read only by the explicit batch lane"
                                                           : "the closed profile's own launch environment");
    }
}

// The values the lane understands, and the ones it must refuse rather than guess at.  `orin_shared_mtp_cuda.hpp` reads
// exactly "1" as on, so "1x" or "2" turning the witness on by atoi would print a witness the operator never asked for -
// and, on the board, would print one nobody priced.
int witness_checks = 0;

void witness_values() {
    std::printf("witness values on the sampled-MTP lane\n");
    expect(true, "STRATA_MTP_WITNESS=1", true, "the value the witness reads as on");
    expect(true, "STRATA_MTP_WITNESS=0", true, "the value the witness reads as off, stated rather than left unset");
    for (const char* bad : {"STRATA_MTP_WITNESS=2", "STRATA_MTP_WITNESS=10", "STRATA_MTP_WITNESS=01",
                            "STRATA_MTP_WITNESS=true", "STRATA_MTP_WITNESS=yes", "STRATA_MTP_WITNESS=1 ",
                            "STRATA_MTP_WITNESS= 1", "STRATA_MTP_WITNESS=", "STRATA_MTP_WITNESS=1x"})
        expect(false, bad, true, "not a value the lane understands");
    expect(false, "STRATA_MTP_WITNESSX=1", true, "a different name is not this switch");
    expect(false, "STRATA_MTP_WITNESS_FORCE=1", true, "no force hatch for a measurement");
    expect(false, "STRATA_MTP_WITNESS", true, "an entry without a value is not an assignment");
    witness_checks = 14;
}

// Everything else that could change what the engine decides, or which backend it configures itself from, stays refused -
// on the batch lane too.  Admitting the witness must not become a general door.
void unrelated_overrides() {
    std::printf("unrelated overrides, on the sampled-MTP lane\n");
    for (const char* entry : {"STRATA_SPEC_FIXED=1", "STRATA_ADAPT_OVERLAP=1", "STRATA_LOGITS_DUMP=1",
                              "STRATA_DETERMINISTIC=1", "STRATA_PEER_AUTONOMOUS=1", "STRATA_SEED=1",
                              "STRATA_MEM_ADMIT=0", "STRATA_MEM_ADMIT=strict;STRATA_SPEC_FIXED=1",
                              "STRATA_PREFILL_CPU_SHARE=1", "STRATA_MEM_RESERVE_GIB=4", "STRATA_MTP=1",
                              "CUBLAS_WORKSPACE_CONFIG=:4096:8", "CUBLAS_LOGINFO_DBG=1",
                              "CUDA_LAUNCH_BLOCKING=1", "CUDA_MODULE_LOADING=LAZY", "CUDA_DEVICE_MAX_CONNECTIONS=1"})
        expect(false, entry, true, "a knob or a backend hook, not this lane's measurement");
    expect(true, "CUDA_VISIBLE_DEVICES=0", true, "unchanged: the card selection the profile already admitted");
    // The rule has always constrained Strata, cuBLAS and CUDA names and left other names to the launcher's own clean
    // environment (engine_environment passes a six-key dict, so LD_PRELOAD and a thread count are never in it).  Admitting
    // the witness changes nothing about that.
    for (const char* entry : {"LD_PRELOAD=/mnt/ssd/override.so", "MallocNanoZone=0", "OMP_NUM_THREADS=1",
                              "LANG=C.UTF-8"})
        expect(true, entry, true, "unchanged: a name this rule has never constrained");
}

// The serial shared-KV serving lane and the two-owner and four-slot probes keep the rule they have always had: they do
// not read the witness, so they do not admit it.  The one-argument form is what those launches call.
void other_lanes_unchanged() {
    std::printf("serial serving lane and the owner probes\n");
    for (const auto& entry : kGateLaunch) expect(true, entry, false, "the gate's environment is unchanged");
    expect(false, "STRATA_MTP_WITNESS=1", false, "the serial lane never constructs the sampled-MTP adapter");
    expect(false, "STRATA_MTP_WITNESS=0", false, "not admitted where it is not read");
    for (const char* entry : {"STRATA_MTP_WITNESS=1", "STRATA_SPEC_FIXED=1", "STRATA_MEM_ADMIT=0"})
        expect(false, entry, false, "the probe's own call site, which passes no lane");
    // The overload the probes call must keep refusing what it always refused.
    if (environment_entry_allowed("STRATA_MTP_WITNESS=1") || !environment_entry_allowed("STRATA_MEM_ADMIT=strict") ||
        environment_entry_allowed("STRATA_SPEC_FIXED=1") || !environment_entry_allowed("CUDA_VISIBLE_DEVICES=0") ||
        environment_entry_allowed("CUDA_LAUNCH_BLOCKING=1") || environment_entry_allowed("no_equals_sign")) {
        ++failures;
        std::printf("  the one-argument rule changed what the probes admit\n");
    } else {
        ++checked;
    }
}

}   // namespace

int main() {
    run("sampled-MTP diagnostic launch environment", kSampledMtpLaunch, true);
    run("sampled-MTP qualification gate launch environment", kGateLaunch, true);
    witness_values();
    unrelated_overrides();
    other_lanes_unchanged();
    if (failures) {
        std::printf("ORIN-LAUNCH-ENVIRONMENT-TEST-FAILED failures=%d checked=%d\n", failures, checked);
        return 1;
    }
    std::printf("ORIN-LAUNCH-ENVIRONMENT-TEST-OK checked=%d launch_entries=%d witness_values_checked=%d "
                "batch_lane_admits_witness=1 other_lanes_refuse_it=1\n", checked,
                static_cast<int>(kSampledMtpLaunch.size()), witness_checks);
    return 0;
}
