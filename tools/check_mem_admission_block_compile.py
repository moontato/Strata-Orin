#!/usr/bin/env python3
"""check_mem_admission_block_compile.py - the STRATA_MEM_ADMIT code of src/program/generate.cpp, compiled and run.

generate.cpp as a whole needs a CUDA toolkit, a model and a GPU; this needs a C++ compiler.  What is sliced out is the
production admission code, in the four pieces it lives in, each piece taken verbatim:

  S1  the machinery: the mode read and its typo diagnostic, strict_keeps_what_was_asked, experts_and_cache,
      ask_admission - the ledger builder, at the engine's own figures.
  S2  the --batch normalization: the point where upstream turns --batch off or cuts it to what a window holds.
  S3  the second ask and the slot carve loop: where a slot that does not fit is met.
  S4  "not two slot sessions fit".

The engine functions they call (session_bytes, session_init, qsa_kv_host_bytes, qsa_state_bytes, the experts' layout,
cudaMalloc, cudaMemGetInfo) are declared as stubs the case controls; the arithmetic they price WITH
(include/strata/core/kv_backing.hpp, include/strata/core/mem_admission.hpp) is compiled as it is, not stubbed.  If a
piece in the file does not compile, or does not behave, this says so.

The cases use configurations the engine accepts, not fixtures it would reject: the priced-elastic case runs with
--batch 0, which is the only configuration that has elastic pools at all (the gate in generate.cpp keeps --kv-grow out
of batch mode), and the cases that exercise the batch path run with the elastic pools off.  A fixture with elastic pools
AND batch slots would test a state the engine cannot be in.

  1   unset                        nothing runs, the start continues
  2   advisory, over budget        both ledgers print, the shortfall is named, the start continues
  3   strict, over budget at the FIRST ask    it refuses before any arena is cudaMalloc'd, and the second ask never runs
  4   strict, --batch 0 with elastic K/V      the elastic lines print - the branch a batch-only ledger could never reach
  5   strict, --batch 4 that a window would cut to 3   it refuses instead of cutting
  6   advisory, the same            upstream's cut happens and the start continues
  7   strict, a slot whose cudaMalloc fails   it refuses instead of running with fewer slots
  8   advisory, the same            upstream's degradation happens and the start continues
  9   strict, only one slot was left   it refuses instead of turning --batch off
  10  advisory, the same               upstream turns --batch off and the start continues
  14  strict, cudaMemGetInfo silent    the ledger says what could not be read and the start returns 1
  11  strict, integrated status unknown       it refuses: the pool question is unanswered, not answered
  12  advisory, integrated status unknown     it prices as two pools, says so, and the start continues
  13  a typo in STRATA_MEM_ADMIT    one diagnostic, no ledger
  16  strict, two owners when only one arena fits   it refuses
  17  strict, both owner arenas fit with the reserve  the start continues
  18  strict, --orin-shared-kv when the shared payload and four arenas do not fit   it refuses, and no arena is
      cudaMalloc'd
  19  strict, --orin-shared-kv fits with the 8 GiB board reserve   the start continues, priced as four private
      arenas plus one preallocated resident INT8 payload
  20  strict, --orin-shared-kv --orin-shared-mtp-batch, fits   the batch ledger prices FOUR owner-private MTP K/V states
      (not the serialized drafter line), four MTP compute/head reserves and four pinned staging reserves, and the state is
      priced with the drafter's own window ring, which the stub prints
  21  strict, a fixture a serialized shared-KV run fits (21 GiB free, 8 GiB kept)   the batch lane's own charge is what a
      serialized run did not need: it refuses, with the four-state line on the ledger
  22  strict, no batch flag, resident off   the serialized drafter line prices with ring=-1 (the whole context) - the
      expression the batch flag switches, kept in front of the batch cases

Exit 0 when every case behaves as stated.  No GPU, no CUDA, no model, no download.
"""
import os
import re
import subprocess
import sys
import tempfile

ENGINE = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "engine")
GEN = os.path.join(ENGINE, "src", "program", "generate.cpp")

GiB = 1 << 30
MiB = 1 << 20

SLICES = [
    ("S1 machinery",
     "    // ---- Memory admission (STRATA_MEM_ADMIT=strict|advisory)",
     "    {\n        const strata::core::OnDevice on0(primary_device);"),
    ("S2 batch normalization",
     "    if (o.batch != 0) {\n        const int cap = strata::kernels::kVerifyMaxT;",
     "        }\n    }\n"),
    ("S3 the second ask and the carve loop",
     "        // The second ask: the batch slots about to be carved.",
     "        for (auto& v : bslot_ss) if ((int) v.size() > fit) v.resize((size_t) fit);   // the same count on every stage"),
    ("S4 not two slots fit",
     "        if (fit < 2) {",
     "        } else {\n            const int n = slots_in_windows(fit);"),
]

PREAMBLE = r"""
// ---- what the sliced pieces call, and the numbers a case hands them ----------------------------------------
#include "strata/core/geometry.hpp"      // the real ModelGeometry, not a look-alike
#include "strata/core/kv_backing.hpp"
#include "strata/core/mem_admission.hpp"
#include "strata/kernels/kv_stream.hpp"  // the real KV format enums the pricing switches on

#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <memory>
#include <string>
#include <vector>

// generate.cpp defines this for a plain Linux CUDA build (`#if defined(__linux__) && ...` at its line 51), and the
// admission pieces contain #ifdef-guarded shared-pool pricing.  Without it this screen would compile a version of the
// admission code the serving engine never runs.
#define STRATA_ORIN_SHARED_PROBE 1

#define CUDA_STUB_OK 0
#define cudaSuccess CUDA_STUB_OK
static int cudaGetDevice(int* d) { *d = 0; return CUDA_STUB_OK; }
static int cudaGetLastError() { return CUDA_STUB_OK; }
static int cudaDeviceSynchronize() { return CUDA_STUB_OK; }
static size_t g_alloc_calls = 0, g_alloc_fail_at = CASE_MALLOC_FAILS;   // CASE_MALLOC_FAILS: which slot's cudaMalloc answers no
static uint64_t g_alloc_bytes = 0;
static int cudaMalloc(void** p, size_t n) {
    g_alloc_bytes += n;
    if (g_alloc_calls == g_alloc_fail_at) return 1;
    ++g_alloc_calls;
    *p = (void*) 0x1;                       // a token the sliced code only compares against nullptr
    return CUDA_STUB_OK;
}
static int cudaFree(void*) { return CUDA_STUB_OK; }
static int cudaMemGetInfo(size_t* free_b, size_t* total_b) { *free_b = CASE_DEVICE_FREE; *total_b = CASE_DEVICE_TOTAL; return CUDA_STUB_OK; }

namespace strata::core {
struct SessionState { void* buf = nullptr; };
struct OnDevice { explicit OnDevice(int) {} };
strata::kernels::QsaShapes qsa_shapes(const ModelGeometry&) {   // layout.hpp's function, at a q4_lite model's shapes
    strata::kernels::QsaShapes s{};
    s.n_head = 16; s.n_head_kv = 2; s.head_dim = 256; s.idx_dim = 128; s.idx_block = 4; s.page_size = 4; s.n_rot = 64;
    return s;
}
uint64_t session_bytes(const ModelGeometry&, int64_t, int64_t, int64_t, int64_t) { return CASE_ARENA; }
// The shared-pool sizing, at the figures the qualified four-slot board run recorded: one 5,536,481,280-byte
// INT8 payload and four private arenas of 479,904,512 bytes.  Stubbed like every other engine call here.
uint64_t session_shared_q8_bytes(const ModelGeometry&, int64_t, int64_t) { return CASE_SHARED_ARENA; }
uint64_t orin_shared_q8_payload_bytes(const ModelGeometry&) { return CASE_SHARED_PAYLOAD; }
int session_init(const ModelGeometry&, int64_t, int64_t, void*, SessionState&, int64_t, int64_t) { return CASE_INIT_OK; }
void session_zero(SessionState&, const ModelGeometry&, void*, void*) {}
uint64_t qsa_kv_host_bytes() { return CASE_HOST_MEASURED; }
uint64_t qsa_state_bytes(const ModelGeometry&, int64_t cells, bool shared, int64_t ring) {
    // What the caller priced the state WITH: the batch lane hands the drafter's window ring, the serialized lane hands its
    // resident length or -1.  Printing it lets a case tell the two expressions apart instead of trusting a total.
    std::fprintf(stderr, "STUB: drafter state priced with cells=%lld ring=%lld shared=%d\n",
                 (long long) cells, (long long) ring, shared ? 1 : 0);
    return CASE_DRAFTER;
}
// generate.cpp:8782 prices each owner's MTP compute/head reserve with this; a case states the figure it answers with.
class MtpDrafter {
  public:
    static int64_t reserve_mib(const std::string& rt_dir, int64_t base_mib) {
        return rt_dir.empty() ? base_mib : CASE_MTP_RESERVE_MIB;
    }
};
uint64_t vmm_granularity() { return 2ull << 20; }
bool qsa_kv_elastic() { return CASE_ELASTIC; }              // --kv-grow's pools: only with --batch 0
int64_t qsa_kv_elastic_cells() { return CASE_ELASTIC_CELLS; }
bool qsa_kv_hybrid() { return false; }
bool qsa_kv_q4() { return false; }
bool qsa_kv_int8() { return true; }                          // --kv int8, the configuration the board runs
int64_t qsa_kv_resident() { return CASE_RESIDENT; }         // 0 = KV streaming (pinned host copies)
}  // namespace strata::core

// The reserve the drafter's own stage asks for, as include/strata/program/stage_reserve.hpp states it.
namespace strata::program::stage_reserve { constexpr int64_t kDrafterMib = 1000; }

namespace strata::kernels {
static const int kVerifyMaxT = 3;                            // a batch window's rows - the cap --batch is cut to
namespace cpu {
struct ExpertLayout {
    int native = 0; int sk = 1; uint64_t total = CASE_EXPERTS, max_blob = 0; std::vector<uint64_t> bytes;
    uint64_t blob_bytes(int64_t) const { return 0; }
};
inline const ExpertLayout& expert_layout() { static ExpertLayout x; return x; }
}  // namespace cpu
}  // namespace strata::kernels

namespace strata::core::detail { struct HostMemory { long long available = 0; unsigned long long cgroup_limit = ~0ull; }; }

namespace strata::core::admission {
// read_facts is src/core/mem_admission.cpp's half (it needs the runtime); here the case answers for the board.
Facts read_facts(int) {
    Facts f;
    f.ram_total = CASE_RAM_TOTAL;
    f.reserve = CASE_RESERVE;
    f.integrated_seen = CASE_INTEGRATED;                     // 1 shared, 0 separate, -1 nobody answered
    f.unified = CASE_INTEGRATED == 1;
    f.source = "stubbed board (the admission code's own arithmetic, the case's own figures)";
    if (CASE_INTEGRATED == 1) f.source_unified = "one pool (stubbed integrated device)";
    else if (CASE_INTEGRATED == 0) f.source_unified = "two pools (stubbed discrete device)";
    else f.source_unified = "integrated status unknown (stubbed: the attribute did not answer)";
#if ADM_CASE_FIGURES_MISSING
    f.device_known = false;
    f.host_known = true;
    f.ram_available = CASE_RAM_AVAILABLE;
    f.why = "cudaMemGetInfo did not answer (the aperture is unknown and the pool is shared)";
    return f;
#endif
    f.ok = true; f.device_known = true; f.host_known = true;
    f.device_total = CASE_DEVICE_TOTAL;
    f.device_free = CASE_DEVICE_FREE;
    f.ram_available = CASE_RAM_AVAILABLE;
    return f;
}
}  // namespace strata::core::admission

static const uint64_t GiB = 1ull << 30, MiB = 1ull << 20;
"""

# The variables the sliced pieces read, in the same shapes generate.cpp holds them in.
DRIVER = r"""
    strata::core::ModelGeometry g{};
    g.n_layers = 40; g.qsa_interval = 4;          // n_qsa_layers() is derived from these: 10 attention layers
    struct Opts { int64_t max_context = 262144; int spec = 2; int batch = CASE_BATCH; int serve = 1;
                  int64_t prompt_cache = 1; int64_t conversation_cache_mib = CASE_CONVO_CACHE_MIB;
                  bool orin_two_owner_probe = CASE_TWO_OWNER;
                  bool orin_four_slot_probe = false;
                  bool orin_shared_kv = CASE_SHARED_KV;  // --orin-shared-kv: serving on the shared pool
                  bool orin_probe() const { return orin_two_owner_probe || orin_four_slot_probe; }
                  bool orin_shared_storage() const { return orin_four_slot_probe || orin_shared_kv; }
                  bool orin_shared_mtp_batch = CASE_MTP_BATCH;   // --orin-shared-mtp-batch (generate.cpp:1131)
                  int64_t mtp_window = CASE_MTP_WINDOW;          // --mtp-window (generate.cpp:1084)
                  std::string mtp = CASE_MTP_PATH;               // the draft runtime directory (empty = none)
                  int64_t vram_reserve_mib = 8192; } o{};
    const int64_t K = 8;
    struct Stage { int dev; int64_t lb, le; };
    std::vector<std::unique_ptr<Stage>> stages{};
    bool multi_gpu = false; bool split_same = false; bool batch_mtp = false;
    std::vector<int64_t> split_at{};
    std::vector<std::vector<std::unique_ptr<strata::core::SessionState>>> bslot_ss;
    bslot_ss.resize(1);
    int fit = 0;   // generate.cpp's own fit, handed here as CASE_FIT
    auto slots_in_windows = [&](int n) { return n > strata::kernels::kVerifyMaxT ? strata::kernels::kVerifyMaxT : n; };
    const uint64_t later_gib = 0, avail = 0, slot_host = 0; (void) later_gib; (void) avail; (void) slot_host;
"""

TAIL = r"""
    std::fprintf(stderr, "AFTER-ADMISSION: the start continued (--batch now %d, %zu stage vectors, %d slot%s carved)\n",
                 o.batch, bslot_ss.size(), fit, fit == 1 ? "" : "s");
    return 0;
}
"""


def main():
    cxx = os.environ.get("CXX") or "c++"
    if not os.path.isfile(GEN):
        print("SKIPPED: src/program/generate.cpp is not in this tree")
        return 77
    with open(GEN, "r", encoding="utf-8") as f:
        gen = f.read()
    pieces = []
    for name, start, end in SLICES:
        i = gen.find(start)
        if i < 0:
            print(f"SKIPPED: {name} is not in src/program/generate.cpp (its marker moved)")
            return 77
        j = gen.find(end, i)
        if j < 0:
            print(f"SKIPPED: {name} has no end marker")
            return 77
        if name == "S4 not two slots fit":
            j = gen.find("        } else {", i)   # keep the if's own closing brace, drop its else branch
            pieces.append((name, gen[i:j + 9]))
        elif name == "S2 batch normalization":
            pieces.append((name, gen[i:j + len(end)]))   # its own closing braces belong to the slice
        else:
            pieces.append((name, gen[i:j]))
    print("sliced " + "; ".join(f"{n} ({len(t.splitlines())} lines)" for n, t in pieces))

    # Each piece must be the code the decision is made with, not a look-alike.
    for name, text in pieces:
        for needle in {"S1 machinery": ["STRATA_MEM_ADMIT", "mode_from_env", "ask_admission", "strict_keeps_what_was_asked",
                                        "experts_and_cache", "read_facts", "kv_elastic_reserve_bytes", "plan.admit",
                                        "orin_shared_mtp_batch", "four owner-private MTP K/V states (upper bound)"],
                       "S2 batch normalization": ["strict_keeps_what_was_asked", "o.batch = 0", "slots_in_windows"],
                       "S3 the second ask and the carve loop": ["ask_admission(fit", "strict_keeps_what_was_asked", "fit = b"],
                       "S4 not two slots fit": ["strict_keeps_what_was_asked", "bslot_ss.clear()"]}[name]:
            if needle not in text:
                print(f"FAIL: {name} no longer contains {needle!r}")
                return 1
    if "ask_admission(0, 0" not in gen:
        print("FAIL: the first ask (before any session arena is allocated) is not in src/program/generate.cpp")
        return 1

    cases = [
        (1, "unset", dict(),
         dict(exit=0, must=["AFTER-ADMISSION"], must_not=["charged", "refusing", "memory admission"])),
        (2, "advisory, over budget", dict(),
         dict(exit=0, env={"STRATA_MEM_ADMIT": "advisory"}, must=["memory admission (advisory, one shared pool) before the sessions' arenas",
                            "memory admission (advisory, one shared pool) before the batch slots",
                            "short by", "AFTER-ADMISSION"], must_not=["refusing to start"])),
        (3, "strict, over budget at the first ask", dict(),
         dict(exit=1, env={"STRATA_MEM_ADMIT": "strict"}, must=["memory admission (strict, one shared pool) before the sessions' arenas",
                            "refusing to start at before the sessions' arenas"],
              must_not=["before the batch slots", "AFTER-ADMISSION"])),
        (4, "strict, --batch 0 with elastic K/V (the configuration --kv-grow needs)",
         dict(CASE_BATCH=0, CASE_ELASTIC="true",
              CASE_DEVICE_FREE=40 * GiB, CASE_RAM_AVAILABLE=45 * GiB),
         dict(exit=0, env={"STRATA_MEM_ADMIT": "strict"}, must=["before the sessions' arenas", "elastic K/V: mapped now (the sessions)",
                            "elastic K/V: growth to --max_context", "elastic K/V: address space",
                            "AFTER-ADMISSION"], must_not=["before the batch slots", "refusing"])),
        (5, "strict, --batch 4 a window would cut to 3", dict(CASE_BATCH=4, CASE_ELASTIC="false",
                                                               CASE_DEVICE_FREE=40 * GiB, CASE_RAM_AVAILABLE=45 * GiB),
         dict(exit=1, env={"STRATA_MEM_ADMIT": "strict"}, must=["would be cut to 3", "refusing to start"], must_not=["AFTER-ADMISSION", "--batch 4 is off"])),
        (6, "advisory, --batch 4 a window cuts to 3", dict(
                                                            CASE_BATCH=4, CASE_ELASTIC="false",
                                                            CASE_DEVICE_FREE=40 * GiB, CASE_RAM_AVAILABLE=45 * GiB),
         dict(exit=0, env={"STRATA_MEM_ADMIT": "advisory"}, must=["a batch window holds at most 3 rows, so 3 slots", "AFTER-ADMISSION"],
              must_not=["refusing to start"])),
        (7, "strict, slot 1's cudaMalloc answers no", dict(
                                                            CASE_MALLOC_FAILS=1, CASE_ELASTIC="false",
                                                            CASE_DEVICE_FREE=40 * GiB, CASE_RAM_AVAILABLE=45 * GiB),
         dict(exit=1, env={"STRATA_MEM_ADMIT": "strict"}, must=["does not fit on CUDA0", "refusing to start"], must_not=["AFTER-ADMISSION"])),
        (8, "advisory, slot 1's cudaMalloc answers no", dict(
                                                              CASE_MALLOC_FAILS=1, CASE_ELASTIC="false",
                                                              CASE_DEVICE_FREE=40 * GiB, CASE_RAM_AVAILABLE=45 * GiB),
         dict(exit=0, env={"STRATA_MEM_ADMIT": "advisory"}, must=["slot 1's session does not fit on CUDA0", "AFTER-ADMISSION"],
              must_not=["refusing to start"])),
        (9, "strict, the recommendation left one slot", dict(CASE_FIT=1,
                                             CASE_ELASTIC="false", CASE_DEVICE_FREE=40 * GiB, CASE_RAM_AVAILABLE=45 * GiB),
         dict(exit=1, env={"STRATA_MEM_ADMIT": "strict"}, must=["not two slot sessions fit", "refusing to start"], must_not=["AFTER-ADMISSION"])),
        (10, "advisory, the recommendation left one slot", dict(CASE_FIT=1,
                                                 CASE_ELASTIC="false", CASE_DEVICE_FREE=40 * GiB, CASE_RAM_AVAILABLE=45 * GiB),
         dict(exit=0, env={"STRATA_MEM_ADMIT": "advisory"}, must=["--batch is off: not two slot sessions fit", "AFTER-ADMISSION"],
              must_not=["refusing to start"])),
        (11, "strict, integrated status unknown", dict(
                                                        CASE_INTEGRATED=-1, CASE_DEVICE_FREE=40 * GiB,
                                                        CASE_RAM_AVAILABLE=45 * GiB),
         dict(exit=1, env={"STRATA_MEM_ADMIT": "strict"}, must=["card and system pools", "integrated status is unknown", "STRATA_MEM_UNIFIED",
                            "refusing to start"], must_not=["AFTER-ADMISSION"])),
        (12, "advisory, integrated status unknown", dict(
                                                          CASE_INTEGRATED=-1, CASE_DEVICE_FREE=40 * GiB,
                                                          CASE_RAM_AVAILABLE=45 * GiB),
         dict(exit=0, env={"STRATA_MEM_ADMIT": "advisory"}, must=["card and system pools", "integrated status is unknown", "AFTER-ADMISSION"],
              must_not=["refusing to start"])),
        (14, "strict, cudaMemGetInfo did not answer", dict(CASE_FIGURES_MISSING=1),
         dict(exit=1, env={"STRATA_MEM_ADMIT": "strict"}, must=["are not available", "cudaMemGetInfo did not answer",
                                                                "refusing to start"], must_not=["AFTER-ADMISSION"])),
        (15, "a pack whose expert layout was never read (nothing to charge)",
         dict(CASE_EXPERTS=0, CASE_ELASTIC="false", CASE_DEVICE_FREE=40 * GiB, CASE_RAM_AVAILABLE=45 * GiB),
         dict(exit=0, env={"STRATA_MEM_ADMIT": "advisory"},
              must=["not priced by any ask: the experts' VRAM cache slots (expert_cache.cpp:662", "AFTER-ADMISSION"],
              must_not=["the experts' host bytes are charged as a line above", "with that line and"])),
        (13, "a typo in STRATA_MEM_ADMIT", dict(),
         dict(exit=0, env={"STRATA_MEM_ADMIT": "stricty"}, must=["STRATA_MEM_ADMIT='stricty' is neither",
                                                                 "AFTER-ADMISSION"],
              must_not=["charged", "memory admission ("])),
        (16, "strict, two owners when only one arena fits",
         dict(CASE_TWO_OWNER=1, CASE_BATCH=0, CASE_RESIDENT=0, CASE_EXPERTS=0, CASE_RESERVE=0),
         dict(exit=1, env={"STRATA_MEM_ADMIT": "strict"},
              must=["two persistent owner session arenas", "refusing to start"],
              must_not=["drafter (MTP) K/V state", "before the batch slots", "AFTER-ADMISSION"])),
        (17, "strict, both owner arenas fit with the reserve",
         dict(CASE_TWO_OWNER=1, CASE_BATCH=0, CASE_RESIDENT=0, CASE_EXPERTS=0, CASE_RESERVE=0, CASE_DEVICE_FREE=17 * GiB),
         dict(exit=0, env={"STRATA_MEM_ADMIT": "strict"},
              must=["two persistent owner session arenas", "AFTER-ADMISSION"],
              must_not=["drafter (MTP) K/V state", "before the batch slots", "refusing"])),
        (18, "strict, --orin-shared-kv when the shared payload and four arenas do not fit",
         dict(CASE_SHARED_KV=1, CASE_BATCH=0, CASE_RESIDENT=0, CASE_EXPERTS=0, CASE_RESERVE=0, CASE_DEVICE_FREE=6 * GiB),
         dict(exit=1, env={"STRATA_MEM_ADMIT": "strict"},
              must=["four private session arenas", "one preallocated resident INT8 payload", "refusing to start"],
              must_not=["drafter (MTP) K/V state", "before the batch slots", "AFTER-ADMISSION",
                        "two persistent owner session arenas"])),
        (19, "strict, --orin-shared-kv fits with the 8 GiB board reserve",
         dict(CASE_SHARED_KV=1, CASE_BATCH=0, CASE_RESIDENT=0, CASE_EXPERTS=0, CASE_RESERVE=8 * GiB,
              CASE_DEVICE_FREE=17 * GiB),
         dict(exit=0, env={"STRATA_MEM_ADMIT": "strict"},
              must=["four private session arenas", "one preallocated resident INT8 payload", "AFTER-ADMISSION"],
              must_not=["drafter (MTP) K/V state", "before the batch slots", "refusing",
                        "two persistent owner session arenas"])),
        # The sampled-MTP lane's own admission.  Case 20 and case 21 are the same fixture except for the device figure,
        # and case 19 is the same fixture without the batch flag: what the four owner-private MTP states, the four
        # drafter reserves and the four pinned staging reserves cost on top of a run the serialized lane fits.
        (20, "strict, --orin-shared-kv --orin-shared-mtp-batch fits with the 8 GiB board reserve",
         dict(CASE_SHARED_KV=1, CASE_MTP_BATCH=1, CASE_MTP_PATH='"mtp-rt-533901b"', CASE_MTP_WINDOW=32768,
              CASE_MTP_RESERVE_MIB=1000, CASE_DRAFTER=900 * MiB, CASE_BATCH=0, CASE_RESIDENT=0, CASE_EXPERTS=0,
              CASE_RESERVE=8 * GiB, CASE_DEVICE_FREE=24 * GiB),
         dict(exit=0, env={"STRATA_MEM_ADMIT": "strict"},
              must=["four owner-private MTP K/V states (upper bound)", "four owner MTP compute/head reserves (conservative)",
                    "four owner MTP pinned staging reserves", "ring=32840", "AFTER-ADMISSION"],
              must_not=["drafter (MTP) K/V state, upper bound", "refusing", "two persistent owner session arenas"])),
        (21, "strict, the fixture case 19 fits, with --orin-shared-mtp-batch",
         dict(CASE_SHARED_KV=1, CASE_MTP_BATCH=1, CASE_MTP_PATH='"mtp-rt-533901b"', CASE_MTP_WINDOW=32768,
              CASE_MTP_RESERVE_MIB=1000, CASE_DRAFTER=900 * MiB, CASE_BATCH=0, CASE_RESIDENT=0, CASE_EXPERTS=0,
              CASE_RESERVE=8 * GiB, CASE_DEVICE_FREE=21 * GiB),   # 13.00 GiB usable: the four states (3.52) + reserves (3.91) push past it
         dict(exit=1, env={"STRATA_MEM_ADMIT": "strict"},
              must=["four owner-private MTP K/V states (upper bound)", "four owner MTP compute/head reserves (conservative)",
                    "four owner MTP pinned staging reserves", "ring=32840", "refusing to start"],
              must_not=["AFTER-ADMISSION", "drafter (MTP) K/V state, upper bound"])),
        (22, "strict, no batch flag, resident off: the serialized drafter line prices with the whole context",
         dict(CASE_SHARED_KV=0, CASE_MTP_BATCH=0, CASE_BATCH=0, CASE_RESIDENT=0, CASE_EXPERTS=0,
              CASE_RESERVE=8 * GiB, CASE_DEVICE_FREE=24 * GiB),
         dict(exit=0, env={"STRATA_MEM_ADMIT": "strict"},
              must=["drafter (MTP) K/V state, upper bound", "ring=-1", "AFTER-ADMISSION"],
              must_not=["four owner-private MTP K/V states", "four owner MTP pinned staging reserves", "refusing"])),
    ]

    defaults = dict(CASE_TWO_OWNER=0, CASE_SHARED_KV=0, CASE_BATCH=2, CASE_ELASTIC="false", CASE_ELASTIC_CELLS=16384, CASE_RESIDENT=4096,
                    CASE_ARENA=4300 * MiB, CASE_SHARED_ARENA=479904512, CASE_SHARED_PAYLOAD=5536481280,
                    CASE_HOST_MEASURED=2600 * MiB, CASE_DRAFTER=300 * MiB,
                    CASE_EXPERTS=8 * GiB, CASE_CONVO_CACHE_MIB=0, CASE_RAM_TOTAL=61 * GiB,
                    CASE_RAM_AVAILABLE=45 * GiB, CASE_RESERVE=8 * GiB, CASE_DEVICE_TOTAL=61 * GiB,
                    CASE_DEVICE_FREE=13 * GiB,            # tight on purpose: the batch cases must not fit
                    CASE_INTEGRATED=1, CASE_MALLOC_FAILS="~0ull", CASE_INIT_OK=1, CASE_FIT="o.batch",
                    CASE_FIGURES_MISSING=0, CASE_MTP_BATCH=0, CASE_MTP_WINDOW=32768, CASE_MTP_PATH='""',
                    CASE_MTP_RESERVE_MIB=1000)

    problems = 0
    with tempfile.TemporaryDirectory() as td:
        inc = os.path.join(ENGINE, "include")
        for num, name, over, expect in cases:
            defs = dict(defaults)
            defs.update(over)
            head = f"#define ADM_CASE {num}\n#define ADM_CASE_FIGURES_MISSING CASE_FIGURES_MISSING\n" + PREAMBLE
            drv = DRIVER
            body = (head + "\nint main() {\n" + drv +
                    "    (void) GiB; (void) MiB;\n" +
                    pieces[0][1] + "\n" +
                    "    if (!ask_admission(0, 0, \"before the sessions' arenas\", \"conversation\")) return 1;\n"
                    + pieces[1][1] + "\n"
                    + "    fit = CASE_FIT;\n"
                    + "    if (o.batch != 0) {\n" + pieces[2][1] + "\n" + pieces[3][1] + "\n" + "    }\n" + TAIL)
            for k in sorted(defs, key=len, reverse=True):   # CASE_ELASTIC_CELLS before CASE_ELASTIC
                body = body.replace(k, str(defs[k]))
            names = list(defaults) + ["CASE_MODE"]
            bad = [ln for ln in body.splitlines() if any(n in ln for n in names)]
            if bad:
                print(f"FAIL: case {num} left a placeholder in: {bad[:3]}")
                return 1
            path = os.path.join(td, f"adm_case_{num}.cpp")
            with open(path, "w", encoding="utf-8") as f:
                f.write(body)
            exe = os.path.join(td, f"adm_case_{num}")
            r = subprocess.run([cxx, "-std=c++17", "-DSTRATA_HAVE_Q4S=1", "-Wall", "-Wextra", "-Wpedantic", "-I" + inc, "-o", exe, path],
                               capture_output=True, text=True)
            if r.returncode != 0:
                print(f"FAIL [{name}] case {num}: the sliced code does not compile:\n{r.stderr[:3000]}")
                problems += 1
                continue
            env = dict(os.environ)
            env.pop("STRATA_MEM_ADMIT", None)
            env.update(expect.get("env", {}))
            run = subprocess.run([exe], capture_output=True, text=True, env=env)
            out = run.stdout + run.stderr
            ok = run.returncode == expect["exit"]
            for m in expect["must"]:
                if m not in out:
                    ok = False
                    print(f"FAIL [{name}] case {num}: {m!r} is missing from its output")
            for m in expect["must_not"]:
                if m in out:
                    ok = False
                    print(f"FAIL [{name}] case {num}: {m!r} appeared when it must not")
            # The diagnostic every ledger that charges the experts' host bytes must carry: the ask adds them as a line
            # (a whole-expert upper bound) and must not, in the same breath, list them among what is already inside the
            # read figures; and because the ask cannot know what is resident in RAM, it must print its total both ways.
            if defs["CASE_EXPERTS"] and not defs["CASE_FIGURES_MISSING"] and "memory admission (" in out:
                for m in ("the experts' host bytes are charged as a line above",
                          "with that line and",
                          "already allocated before any ask (the weights, a pinned n-gram table)",
                          "not priced by any ask: the experts' VRAM cache slots (expert_cache.cpp:662"):
                    if m not in out:
                        ok = False
                        print(f"FAIL [{name}] case {num}: {m!r} is missing from the note the ledger printed")
                if "already allocated (weights, the experts' host arena" in out:
                    ok = False
                    print(f"FAIL [{name}] case {num}: the note calls the same bytes already held and charges them again")
                both = re.search(r"this ask's total is (\d+) MiB with that line and (\d+) MiB without it", out)
                if not both:
                    ok = False
                    print(f"FAIL [{name}] case {num}: the ledger printed one total; it cannot tell which reading of the "
                          f"experts' host bytes is true, so one total is a claim it cannot make")
                else:
                    with_l, without_l = int(both.group(1)), int(both.group(2))
                    want = defs["CASE_EXPERTS"] >> 20
                    if with_l - without_l != want:
                        ok = False
                        print(f"FAIL [{name}] case {num}: the two readings differ by {with_l - without_l} MiB, not by the "
                              f"{want} MiB charged as the experts' host bytes")
            if not ok:
                problems += 1
                print(f"---- case {num} ({name}) output ----\n{out[:3000]}")
            else:
                first = next((ln for ln in out.splitlines() if "memory admission" in ln), "(no ledger printed)")
                print(f"ok  case {num}: {name}: exit {run.returncode}; {first[:120]}")

    if problems:
        print(f"\ncheck_mem_admission_block_compile: {problems} problem(s)")
        return 1
    print("check_mem_admission_block_compile: the admission code in generate.cpp compiles, prices, prints and refuses as stated")
    return 0


if __name__ == "__main__":
    sys.exit(main())
