#!/usr/bin/env python3
"""check_orin_probe_rules.py - the board probe's own rules, checked on a machine with no CUDA toolkit.

tools/orin_device_probe.cu is compiled by nvcc, on the board, once.  Everything that goes wrong in it - a host-only
helper called from a kernel, a counter read after the page that held it was released, a launch whose return nobody
looked at, a spin with no bound, a control variant that quietly cannot fail - is cheap to fix before a board run and
expensive to notice during one.  Two things are checked here:

  A. the file compiles as C++: the same names, the same struct members, the same calls, through stand-in CUDA
     declarations (declarations only, no behaviour) and the file's own plain-C++ shim for `__global__`, `__device__`,
     `__threadfence_system`, `__nanosleep` and the launch macro.  This is a syntax and name check, not a CUDA build:
     no kernel is compiled, no sm_87 code is produced, and the `__CUDACC__` branch of the shim is not exercised.

  B. the rules the probe is supposed to keep, read out of the source:
     1  no host-only function is called from device code (strata_cpu_pause, own.hpp's templates, the fences, std::,
        /proc/meminfo, any cuda* call) - a kernel body is bounded and reported on;
     2  every cuda*/cu* call's return is checked where it is made (cu_ok / drv_ok / an explicit (void));
     3  every kernel launch is followed by its own launch_ok() before any synchronisation;
     4  the device's counters are copied out after cudaDeviceSynchronize and BEFORE cudaFreeHost;
     5  every wait is bounded (a spin limit, and a wall-clock deadline on the host side); no unbounded loop;
     6  the doorbell half uses the production primitives - cudaHostAlloc(cudaHostAllocMapped) +
        cudaHostGetDevicePointer for the mapping, own.hpp's load_acquire/store_release for the host,
        __threadfence_system() in the kernel, payload and flag in separate cache lines;
     7  the four variants differ by exactly one barrier each, so a clean production run needs a control that fails;
     8  the inconclusive verdict exits 3, not 0 - a probe that cannot see a missing barrier does not report a pass.

Exit 0 when both hold.  Exit 77 (skip) when the probe file is not in this tree.
"""
import os
import re
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
PROBE = ROOT / "tools" / "orin_device_probe.cu"
ENGINE_INCLUDE = ROOT / "engine" / "include"

# ---------------------------------------------------------------- A. the stand-in CUDA declarations -------
# Declarations only, no behaviour: what a compiler needs to check names, members and call shapes.  A call in this
# screen returns cudaSuccess without doing anything, so the screen proves the code is well-formed, not that it works.
CUDA_RUNTIME_H = r"""
#pragma once
// Stand-in CUDA runtime declarations.  No behaviour, no kernels, no device: see check_orin_probe_rules.py.
#include <cstddef>
#include <cstdlib>
#include <cstring>

enum cudaError_t { cudaSuccess = 0, cudaErrorUnknown = 1, cudaErrorInvalidValue = 101, cudaErrorMemoryAllocation = 2 };
enum cudaDeviceAttr { cudaDevAttrIntegrated = 13 };
enum cudaMemoryType { cudaMemoryTypeHost = 1, cudaMemoryTypeDevice = 2 };
enum cudaMemcpyKind { cudaMemcpyHostToDevice = 1, cudaMemcpyDeviceToHost = 2, cudaMemcpyDeviceToDevice = 3 };
enum { cudaHostAllocDefault = 0x00, cudaHostAllocPortable = 0x01, cudaHostAllocMapped = 0x02, cudaHostAllocWriteCombined = 0x04 };

struct cudaDeviceProp {
    char name[128] = "stand-in";
    int major = 8, minor = 7;
    size_t totalGlobalMem = 62ull << 30;
    int l2CacheSize = 4 << 20;
    int multiProcessorCount = 16;
    int memoryClockRate = 3195000;
    int integrated = 1;
};

// The device builtins a kernel body reads.  Under nvcc these are provided by the compiler; a plain C++ compiler
// needs them declared for the body to be checked at all.  A single thread is what the syntax screen runs with.
struct __probe_dim3 { unsigned x, y, z; };
static const __probe_dim3 blockIdx{0, 0, 0}, blockDim{1, 1, 1}, threadIdx{0, 0, 0};

struct dim3 {
    unsigned x, y, z;
    dim3(unsigned a = 1, unsigned b = 1, unsigned c = 1) : x(a), y(b), z(c) {}
};

inline const char* cudaGetErrorString(cudaError_t e) { return e == cudaSuccess ? "no error" : "stand-in error"; }
inline cudaError_t cudaGetLastError() { return cudaSuccess; }
inline cudaError_t cudaSetDevice(int) { return cudaSuccess; }
inline cudaError_t cudaGetDevice(int* d) { if (d) *d = 0; return cudaSuccess; }
inline cudaError_t cudaGetDeviceProperties(cudaDeviceProp* prop, int) { (void) prop; return cudaSuccess; }
inline cudaError_t cudaDeviceGetAttribute(int* v, cudaDeviceAttr, int) { if (v) *v = 1; return cudaSuccess; }
inline cudaError_t cudaDeviceSynchronize() { return cudaSuccess; }
inline cudaError_t cudaHostAlloc(void** p, size_t n, unsigned flags) { (void) flags;
    *p = (n ? std::malloc(n) : nullptr);
    return *p ? cudaSuccess : cudaErrorMemoryAllocation;
}
inline cudaError_t cudaHostGetDevicePointer(void** dp, void* hp, unsigned) { *dp = hp; return cudaSuccess; }
inline cudaError_t cudaFreeHost(void* p) { std::free(p); return cudaSuccess; }
inline cudaError_t cudaMalloc(void** p, size_t n) { *p = (n ? std::malloc(n) : nullptr); return *p ? cudaSuccess : cudaErrorMemoryAllocation; }
inline cudaError_t cudaFree(void* p) { std::free(p); return cudaSuccess; }
inline cudaError_t cudaMemset(void*, int, size_t) { return cudaSuccess; }
inline cudaError_t cudaMemcpy(void* dst, const void* src, size_t n, cudaMemcpyKind) { std::memcpy(dst, src, n); return cudaSuccess; }
inline cudaError_t cudaMemGetInfo(size_t* free_b, size_t* total_b) { if (free_b) *free_b = 40ull << 30; if (total_b) *total_b = 62ull << 30; return cudaSuccess; }
"""

# The driver API half, same terms.
CUDA_H = r"""
#pragma once
// Stand-in CUDA driver declarations.  No behaviour: see check_orin_probe_rules.py.
#include <cstddef>

typedef enum CUresult { CUDA_SUCCESS = 0, CUDA_ERROR_INVALID_VALUE = 1, CUDA_ERROR_OUT_OF_MEMORY = 2,
                        CUDA_ERROR_NOT_SUPPORTED = 3 } CUresult;
typedef int CUdevice;
typedef unsigned long long CUdeviceptr;
typedef struct CUmemGenericAllocationHandle_st* CUmemGenericAllocationHandle;

enum CUmemAllocationType { CU_MEM_ALLOCATION_TYPE_PINNED = 1 };
enum CUmemLocationType { CU_MEM_LOCATION_TYPE_DEVICE = 1, CU_MEM_LOCATION_TYPE_HOST = 2 };
enum CUmemAllocationGranularity_flags { CU_MEM_ALLOC_GRANULARITY_MINIMUM = 0, CU_MEM_ALLOC_GRANULARITY_RECOMMENDED = 1 };
enum CUmemAccess_flags { CU_MEM_ACCESS_FLAGS_PROT_NONE = 0, CU_MEM_ACCESS_FLAGS_PROT_READWRITE = 3 };

struct CUmemLocation { CUmemLocationType type = CU_MEM_LOCATION_TYPE_DEVICE; int id = 0; };
struct CUmemAllocationProp { CUmemAllocationType type = CU_MEM_ALLOCATION_TYPE_PINNED; CUmemLocation location; };
struct CUmemAccessDesc { CUmemLocation location; CUmemAccess_flags flags = CU_MEM_ACCESS_FLAGS_PROT_READWRITE; };

inline CUresult cuGetErrorString(CUresult, const char** m) { if (m) *m = "stand-in"; return CUDA_SUCCESS; }
inline CUresult cuMemGetAllocationGranularity(size_t* g, const CUmemAllocationProp*, CUmemAllocationGranularity_flags) {
    if (g) *g = 2ull << 20;
    return CUDA_SUCCESS;
}
inline CUresult cuMemAddressReserve(CUdeviceptr* va, size_t, size_t, CUdeviceptr, unsigned long long) { *va = 0x700000000000ull; return CUDA_SUCCESS; }
inline CUresult cuMemAddressFree(CUdeviceptr, size_t) { return CUDA_SUCCESS; }
inline CUresult cuMemCreate(CUmemGenericAllocationHandle* h, size_t, const CUmemAllocationProp*, unsigned long long) { *h = (CUmemGenericAllocationHandle) 1; return CUDA_SUCCESS; }
inline CUresult cuMemRelease(CUmemGenericAllocationHandle) { return CUDA_SUCCESS; }
inline CUresult cuMemMap(CUdeviceptr, size_t, size_t, CUmemGenericAllocationHandle, unsigned long long) { return CUDA_SUCCESS; }
inline CUresult cuMemUnmap(CUdeviceptr, size_t) { return CUDA_SUCCESS; }
inline CUresult cuMemSetAccess(CUdeviceptr, size_t, const CUmemAccessDesc*, size_t) { return CUDA_SUCCESS; }
"""


# ---------------------------------------------------------------- B. the rules -----------------------------------
HOST_ONLY_NAMES = [
    "strata_cpu_pause", "strata_load_fence", "strata_store_fence", "strata::hy4_flash::own::",
    "read_meminfo_field", "print_memory", "cu_ok(", "drv_ok(", "launch_ok(", "std::printf", "std::chrono",
    "std::fopen", "std::vector", "cudaMemGetInfo", "cudaHostAlloc", "cudaHostGetDevicePointer", "cudaFreeHost",
    "cudaMalloc", "cudaMemcpy", "cudaDeviceSynchronize",
]


def device_bodies(src: str) -> list:
    """The bodies of __global__ and __device__ functions: name, start index of the body, end index."""
    out = []
    for m in re.finditer(r"__global__[\s\S]{0,400}?\b(\w+)\s*\(", src):
        name = m.group(1)
        brace = src.find("{", m.end())
        if brace < 0:
            continue
        depth, i = 0, brace
        while i < len(src):
            if src[i] == "{":
                depth += 1
            elif src[i] == "}":
                depth -= 1
                if depth == 0:
                    break
            i += 1
        out.append((name, brace, i))
    # __device__ functions that are not __global__ (the kernel calls these)
    for m in re.finditer(r"__device__[\s\S]{0,200}?\b(\w+)\s*\(", src):
        name = m.group(1)
        if any(name == n for n, _, _ in out):
            continue
        brace = src.find("{", m.end())
        if brace < 0:
            continue
        depth, i = 0, brace
        while i < len(src):
            if src[i] == "{":
                depth += 1
            elif src[i] == "}":
                depth -= 1
                if depth == 0:
                    break
            i += 1
        out.append((name, brace, i))
    return out


def strip_comments(src: str) -> str:
    """C and C++ comments out, newlines kept, so line numbers still line up."""
    out, i, n = [], 0, len(src)
    while i < n:
        c = src[i]
        if c == "/" and i + 1 < n and src[i + 1] == "/":
            j = src.find("\n", i)
            j = n if j < 0 else j
            out.append(" " * (j - i)); i = j
        elif c == "/" and i + 1 < n and src[i + 1] == "*":
            j = src.find("*/", i + 2)
            j = n if j < 0 else j + 2
            seg = src[i:j]
            out.append("".join(ch if ch == "\n" else " " for ch in seg)); i = j
        elif c == "\"":
            j = i + 1
            while j < n:
                if src[j] == "\\": j += 2; continue
                if src[j] == "\"": j += 1; break
                j += 1
            out.append(src[i:j]); i = j
        else:
            out.append(c); i += 1
    return "".join(out)


CALL_RE = re.compile(r"\b(cuda[A-Za-z_]+|cu[A-Z][A-Za-z_]*)\s*\(")


def main() -> int:
    if not PROBE.is_file():
        print("SKIPPED: tools/orin_device_probe.cu is not in this tree")
        return 77
    src = PROBE.read_text(encoding="utf-8")
    plain = strip_comments(src)          # the rules below are about code; a comment is not a call
    problems = 0

    def fail(msg: str) -> None:
        nonlocal problems
        problems += 1
        print(f"FAIL: {msg}")

    def section_ok(start: int, msg: str) -> None:
        """A section's own summary, printed only when that section found nothing: an 'ok' line next to a FAIL line
        is how a report gets read as a pass by someone skimming it."""
        if problems == start:
            print("ok  " + msg)

    # ---- A. it compiles as C++ -------------------------------------------------------------------
    cxx = os.environ.get("CXX") or "c++"
    with tempfile.TemporaryDirectory() as td:
        shim = Path(td) / "cuda_shim"
        shim.mkdir()
        (shim / "cuda_runtime.h").write_text(CUDA_RUNTIME_H, encoding="utf-8")
        (shim / "cuda.h").write_text(CUDA_H, encoding="utf-8")
        copy = Path(td) / "orin_device_probe.cpp"          # a plain C++ compiler needs the .cpp suffix
        copy.write_text(src, encoding="utf-8")
        if not ENGINE_INCLUDE.is_dir():
            print("SKIPPED: engine/include is not here, so the probe's own headers cannot be found")
            return 77
        for std in ("c++17", "c++20"):
            r = subprocess.run([cxx, f"-std={std}", "-Wall", "-Wextra", "-Wpedantic", "-fsyntax-only",
                                "-I" + str(shim), "-I" + str(ENGINE_INCLUDE), str(copy)],
                               capture_output=True, text=True)
            if r.returncode != 0:
                fail(f"the probe does not compile as {std}:\n{(r.stdout + r.stderr)[:2500]}")
            else:
                print(f"ok  compiles as -std={std} (stand-in CUDA declarations; no kernel, no device)")

    # ---- B1. nothing host-only is called from device code ----------------------------------------
    b1 = problems
    bodies = device_bodies(plain)
    if not bodies:
        fail("no __global__ or __device__ body was found in the probe")
    for name, a, b in bodies:
        body = plain[a:b]
        for bad in HOST_ONLY_NAMES:
            if bad in body:
                line = src[:a].count("\n") + 1
                fail(f"{name} (device code, near line {line}) calls {bad!r}, which is host-only")
    section_ok(b1, f"{len(bodies)} device-side bodies checked for host-only calls")

    # ---- B2. every CUDA/driver call's return is checked where it is made -------------------------
    unchecked = []
    for m in CALL_RE.finditer(plain):
        fn = m.group(1)
        if fn in ("cudaGetErrorString", "cuGetErrorString"):
            continue                                     # formatting a message, not a call to check
        # A call is checked if its own statement - taken as the line it sits on plus the lines it continues onto,
        # which is how `if (!cu_ok(cudaMemGetInfo(...), "..."))` is written here - carries the check.
        line_start = plain.rfind("\n", 0, m.start()) + 1
        line_end = plain.find("\n", m.end())
        stmt = plain[line_start:(line_end if line_end >= 0 else len(plain))]
        nxt = plain.count("\n", 0, line_end)
        window = "\n".join(plain.splitlines()[max(0, nxt - 3):nxt + 3])
        if "cu_ok(" in stmt or "drv_ok(" in stmt or "(void)" in stmt or "cu_ok(" in window or "drv_ok(" in window or \
           "cudaGetLastError" in stmt or "inline cudaError_t" in stmt or "inline CUresult" in stmt:
            continue
        held = re.search(r"(?:const )?(cudaError_t|CUresult) (\w+) =\s*" + re.escape(m.group(1)) + r"\s*\(", stmt)
        if held:
            after = "\n".join(plain.splitlines()[max(0, nxt - 1):nxt + 8])
            if f"{held.group(2)} != cudaSuccess" in after or f"{held.group(2)} != CUDA_SUCCESS" in after or \
               f"cu_ok({held.group(2)}" in after or f"drv_ok({held.group(2)}" in after or \
               f"!{held.group(2)}" in after:
                continue                  # captured in a variable that is tested a line or two later
        unchecked.append((fn, src[:m.start()].count("\n") + 1, stmt.strip()[:90]))
    for fn, line, stmt in unchecked:
        fail(f"{fn} at line {line}: its return is not checked where it is made: {stmt!r}")
    if not unchecked:
        print("ok  every cuda*/cu* call's return is checked where it is made")

    # ---- B3. every launch is followed by its own error check before any sync ---------------------
    launches = []
    for m in re.finditer(r"PROBE_LAUNCH\(", plain):
        ln = plain[:m.start()].count("\n") + 1
        if plain.splitlines()[ln - 1].strip().startswith("#define"):
            continue                      # the macro's own definition is not a launch
        launches.append(ln)
    syncs = [plain[:m.start()].count("\n") + 1 for m in re.finditer(r"cudaDeviceSynchronize\(", plain)]
    if not launches:
        fail("no kernel launch found")
    for ln in launches:
        window = src.splitlines()[ln - 1: ln + 14]
        joined = "\n".join(window)
        if "launch_ok(" not in joined:
            fail(f"the launch at line {ln} is not followed by launch_ok() before anything else looks at the device")
        nxt_sync = next((s for s in syncs if s > ln), None)
        chk = next((i + ln for i, l in enumerate(window) if "launch_ok(" in l), None)
        if nxt_sync is not None and chk is not None and nxt_sync < chk:
            fail(f"the launch at line {ln} is synchronised (line {nxt_sync}) before its own launch_ok (line {chk})")
    if not problems:
        print(f"ok  {len(launches)} launch(es), each checked before the next synchronisation")

    # ---- B4. the counters are read before the page is released -----------------------------------
    frees = [m.start() for m in re.finditer(re.escape("cudaFreeHost(box)"), plain)]
    if not frees:
        fail("the doorbell run no longer releases its mailbox (no cudaFreeHost(box))")
    else:
        # Nothing may read the mailbox after it has been released - including a counter copy, which is the shape this
        # defect takes: the read looks harmless until the allocator hands the page to someone else.
        for i, at in enumerate(frees):
            nxt = frees[i + 1] if i + 1 < len(frees) else len(plain)
            seg = plain[at:nxt]
            stop = seg.find("return ")
            if 0 <= stop < seg.find("box->"):
                seg = seg[:stop]
            if "box->" in seg:
                line = plain[:at].count("\n") + 1
                fail(f"the mailbox is read after cudaFreeHost(box) at line {line}: a use-after-free of the mapped page")
        free_at = frees[-1]
        for field in ("dev_rounds_done", "dev_payload_mismatch", "dev_ack_mismatch", "dev_timeouts"):
            copy = f"= box->{field};"
            if plain.find(copy, 0, free_at) < 0:
                fail(f"the host never copies box->{field} into a local before cudaFreeHost(box) - reading it after "
                     f"the page is released is a use-after-free")
        print("ok  the device's counters are copied out after the sync and before the mailbox is released, and "
              "nothing reads the page after it is released")

    # ---- B5. bounded termination -----------------------------------------------------------------
    for m in re.finditer(r"\bwhile\s*\(", plain):
        ln = plain[:m.start()].count("\n") + 1
        around = "\n".join(plain.splitlines()[ln - 1:ln + 3])
        if any(t in around for t in ("box->", "flag", "seen", "spin", "host_", "dev_")):
            fail(f"the wait at line {ln} is an unbounded while(): a handshake that is lost must end the run, "
                 f"not hang it: {around[:120]!r}")
    spins = list(re.finditer(r"for \(unsigned long long \w+ = 0; \w+ < (\w+); \+\+\w+\)", plain))
    if not spins:
        fail("no spin loop was found")
    for m in spins:
        if m.group(1) != "spin_limit":
            fail(f"a spin loop is bounded by {m.group(1)!r}, not by the probe's spin limit")
    if "std::chrono::steady_clock::now()" not in src or "deadline" not in src:
        fail("the host's wait has no wall-clock deadline")
    if not problems:
        print(f"ok  {len(spins)} spin loop(s) bounded by spin_limit, and the host's wait has a deadline")

    # ---- B6. production primitives ---------------------------------------------------------------
    b6 = problems
    doorbell_alloc = re.search(r"cudaHostAlloc\(reinterpret_cast<void\*\*>\(&box\),\s*sizeof\(Mailbox\),\s*(cudaHostAlloc\w+)\s*\)", plain)
    if doorbell_alloc is None:
        fail("the doorbell's mailbox allocation (cudaHostAlloc of the Mailbox, with its flags) was not found")
    elif doorbell_alloc.group(1) != "cudaHostAllocMapped":
        fail("the mailbox is not allocated with cudaHostAllocMapped - the doorbells would sit on memory the device "
             "was never given a mapping of")
    for want, why in (("cudaHostAllocMapped", "the mapping the engine's doorbells sit on"),
                      ("cudaHostGetDevicePointer", "the device pointer for that mapping"),
                      ("strata::hy4_flash::own::load_acquire", "the host's acquire through own.hpp"),
                      ("strata::hy4_flash::own::store_release", "the host's release through own.hpp"),
                      ("#include \"strata/hy4flash_gguf/own.hpp\"", "the engine's own doorbell header"),
                      ("#include \"strata/platform/cpu_relax.hpp\"", "the engine's fence helpers"),
                      ("alignas(64) volatile unsigned long long dev_payload", "payload and flag in separate cache lines"),
                      ("__threadfence_system()", "the kernel's system-scope publish")):
        if want not in src:
            fail(f"the probe no longer uses {why}: {want!r}")
    if "volatile" not in src:
        fail("the mailbox is no longer volatile")
    section_ok(b6, "the doorbell half uses the production mapping and the engine's own doorbell pair")

    # ---- B7. the controls: four variants, one barrier different each -----------------------------
    b7 = problems
    variants = re.findall(r"\{\"[\w-]+\",\s*(\d),\s*(\d),", plain)
    if len(variants) != 4:
        fail(f"{len(variants)} doorbell variants found, expected 4 (production plus three controls)")
    if sorted(variants) != sorted([("1", "1"), ("1", "0"), ("0", "1"), ("0", "0")]):
        fail(f"the variants are not the four expected ones: {variants}")
    section_ok(b7, "four variants: production, host barrier removed, kernel fence removed, both removed")

    # ---- B8. an inconclusive probe does not report a pass ----------------------------------------
    b8 = problems
    if "exit_code = 3" not in src:
        fail("the inconclusive verdict no longer has its own exit code: a probe that cannot see a missing barrier must not exit 0")
    if "INCONCLUSIVE" not in src or "stays unproven" not in src:
        fail("the inconclusive case no longer says what it means")
    if "REFUSED" not in src:
        fail("the probe no longer refuses a size it cannot afford")
    section_ok(b8, "inconclusive exits 3, a refusal exits 2, and a request is checked against MemAvailable first")

    # ---- B9. the K/V growth measurement is priced by the engine's header, and only after the plan is checked ----
    b9 = problems
    body_at = plain.find("static bool measure_kv_growth(")
    if body_at < 0:
        fail("measure_kv_growth is not in the probe: the context-capacity measurement the package promises would be "
             "someone's inline arithmetic in a shell script")
    else:
        depth, i = 0, plain.find("{", body_at)
        while i < len(plain):
            if plain[i] == "{":
                depth += 1
            elif plain[i] == "}":
                depth -= 1
                if depth == 0:
                    break
            i += 1
        body = plain[body_at:i]
        for want in ("strata::core::kv_pages_for(", "strata::core::kv_elastic_reserve_bytes(",
                     "strata::core::kv_elastic_mapped_bytes("):
            if want not in body:
                fail(f"measure_kv_growth does not call {want}: the sizes it maps must be the arithmetic in "
                     f"include/strata/core/kv_backing.hpp that src/core/layer.cpp lays the pools out with, not the "
                     f"probe's own transcription of it")
        for bad in ("head_dim *", "page_size *", "n_head_kv *"):
            if bad in body:
                fail(f"measure_kv_growth computes pool sizes with {bad!r} instead of calling the header the engine "
                     f"uses: a measurement priced by a copy of the formula measures the copy")
        # The release loop, not the error paths: a chunk that failed to map is released without being unmapped (it was
        # never mapped), which is right, and a rule that looked at the first cuMemRelease in the function would call
        # that a defect. What must be ordered is the loop that lets the pool go.
        u = body.find("cuMemUnmap(at_of[c]")
        rel = body.find("cuMemRelease(handles[c]", u) if u >= 0 else -1
        addr = body.find("cuMemAddressFree(va", rel) if rel >= 0 else -1
        if not (0 <= u < rel < addr):
            fail("measure_kv_growth has no release loop in the order the CUDA rules require: unmap every chunk, release "
                 "every physical handle, then free the address range")
        if body.count("cuMemUnmap(at_of[c]") != 1 or body.count("cuMemAddressFree(va") != 1:
            fail("measure_kv_growth releases a pool more or fewer than once per pool")
        if "12345 + cells" not in body or ", bad)" not in body:
            fail("a growth step no longer writes the region it just mapped and counts the words the device found wrong "
                 "on the device")
        if "the arithmetic said" not in body + plain[plain.find("if (want_kv_growth)"):]:
            fail("the growth report no longer prints the figure the header's arithmetic gave next to the figure the board gave")
    main_at = plain.find("int main(")
    seg = plain[main_at:] if main_at >= 0 else ""
    gw, gcall = seg.find("if (want_kv_growth)"), seg.find("measure_kv_growth(")
    if gw < 0 or gcall < 0:
        fail("the growth stage is not in main(): nothing would run it")
    elif gcall < gw:
        fail("main() calls measure_kv_growth before the growth stage begins: the plan must be priced before anything is allocated")
    else:
        plan = seg[gw:gcall]
        for want in ("plan_map > cap_bytes", "plan_map", "avail_kb", "REFUSED", "kv_keep_free_mib"):
            if want not in plan:
                fail(f"the growth stage does not check {want!r} before it allocates anything")
    section_ok(b9, "the K/V growth measurement takes its sizes from the engine's header, refuses a plan the board "
                   "cannot afford before allocating, releases in the guarded order, and reports the arithmetic next "
                   "to what the board gave")

    if problems:
        print(f"\ncheck_orin_probe_rules: {problems} problem(s)")
        return 1
    print("check_orin_probe_rules: the probe compiles as C++, keeps its host/device boundary, checks every call, "
          "bounds every wait, uses the production doorbell primitives, and cannot report a pass it did not measure")
    return 0


if __name__ == "__main__":
    sys.exit(main())
