// orin_device_probe.cu - what a board actually answers, with no model and no weights.
//
// A validation tool, not engine code: nothing in the build compiles this file, and it is meant to be compiled per
// board by the board's own compiler, against that tree's own headers, so the doorbell half measures the primitives
// the engine uses rather than a look-alike:
//
//     nvcc -O2 -std=c++17 -I<tree>/engine/include -I<build>/strata_geometry -lcuda tools/orin_device_probe.cu -o orin_device_probe
//     ./orin_device_probe --all
//
// The second -I is the directory cmake/strata_geometry.cmake writes geometry_selected.hpp into.  With it the probe is
// compiled against the SAME model shape the engine was configured with (-DSTRATA_GEOMETRY=q4_lite) and its K/V growth
// measurement prices the model that is actually running; without it the probe measures Flash-Next's shape and says so.
//
// WHAT IT ANSWERS
//   1  Is this GPU's memory the system's RAM (cudaDevAttrIntegrated), and what do cudaMemGetInfo, /proc/meminfo and
//      cuMemGetAllocationGranularity say at the same instant.  These are the figures the shared-pool cap and the
//      admission decision are priced against, read from the driver, not derived.
//   2  The mapped-memory doorbells.  A mailbox page is allocated with cudaHostAlloc(cudaHostAllocMapped) and the
//      device pointer obtained with cudaHostGetDevicePointer - the same mapping the GGUF engine's doorbells sit on.
//      The host publishes and spins with strata::hy4_flash::own::store_release / load_acquire (include/strata/
//      hy4flash_gguf/own.hpp); the kernel publishes with plain volatile stores ordered by __threadfence_system(),
//      which is what the engine's kernels do.  Payload and flag sit in different cache lines, and each round stores
//      the payload, fences, then stores the flag that announces it - in both directions - with an acknowledgement the
//      other side must see before it advances.  A round counts as broken when the flag announced round N and the
//      payload that arrives is not round N's payload (what a missing barrier is expected to produce), or when either
//      side waits past its spin limit.  Four variants run: the production arrangement, and three controls that remove
//      one barrier each.  A control that never fails means the probe cannot see a missing barrier, and the clean
//      production run then proves nothing: that is reported as inconclusive, not as a pass.
//   3  What mapping K/V backing costs.  Address space is reserved with cuMemAddressReserve and physical chunks are
//      created and mapped at the board's own granularity, one chunk at a time, timed, with cudaMemGetInfo and
//      MemAvailable read before and after - the measurement behind "preallocate the whole 262,144-token context, or
//      let --kv-grow map it as a conversation lengthens".  On a board whose memory is shared, whether mapped device
//      chunks also come out of MemAvailable is answered by the two figures moving together.  The mapped range is then
//      written by a kernel, checked on the device and copied back, unmapped and released.  A pinned host allocation
//      (the shape of a streamed conversation's K/V copy) is measured the same way.  Sizes are small by default and
//      every request is refused if the board cannot afford it.
//   4  What the CONTEXT capacity costs, in the engine's own units.  --kv-growth takes the sizes from
//      strata::core::kv_elastic_reserve_bytes / kv_elastic_mapped_bytes / kv_pages_for (include/strata/core/
//      kv_backing.hpp - the same functions src/core/layer.cpp lays the elastic pools out with and
//      src/core/mem_admission.cpp prices a start with), for the geometry this tree was configured for, and maps them
//      step by step: 16,384 cells, then 32,768, ... up to --kv-cells, which is the shape --kv-grow produces when a
//      conversation lengthens.  Each step prints what the arithmetic said, what the board gave, and how MemAvailable
//      and cudaMemGetInfo moved, so the question "can two 262,144-token contexts live on this board, and does growing
//      them cost anything a start should reserve for" is answered with this board's numbers against the ledger's
//      numbers.  The probe maps each pool's mapped footprint as a contiguous prefix of its reserved range: the byte
//      and chunk counts are the header's (so they are the engine's), the addresses are the probe's, and what the
//      measurement answers is how much physical backing N cells take, not how the engine lays arrays in address space.
//      Nothing is allocated before the request is checked against the arithmetic and against MemAvailable.
//
// EXIT CODES - each means something specific, and a caller must not turn 3 into 0.
//   0  everything ran; the production doorbell variant was clean AND at least one weakened control was detected.
//      The probe can see a missing barrier, so the clean variant means what it is claimed to mean.
//   3  everything ran, the production variant was clean, and every control was clean too: INCONCLUSIVE.  This probe
//      cannot see a missing barrier and the barrier claim stays unproven.
//   2  a request was refused (a size the board cannot afford, a bad flag), or a handshake timed out in the production
//      variant: a wait that did not complete is a failure, not a result.
//   1  a CUDA or driver call failed, a kernel launch or sync failed, or the mapped range was not verified.
//
// WHAT IT DOES NOT DO.  No model, no weights, no token, no server, no service touched.  It allocates briefly and
// frees; on a board running production that is a real - if short - load on the shared pool, which is why the sizes
// are small and the request is checked against MemAvailable before anything is allocated.

#include <cuda.h>
#include <cuda_runtime.h>

#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <string>
#include <vector>

#include "strata/hy4flash_gguf/own.hpp"      // the engine's own doorbell pair: load_acquire / store_release
#include "strata/platform/cpu_relax.hpp"     // strata_cpu_pause() - host side only, never called from the kernel
#include "strata/core/geometry.hpp"          // kCompiledGeometry: the shape this tree was configured for
#include "strata/core/layout.hpp"            // strata::core::qsa_shapes(g): the same shapes the kernels get
#include "strata/core/kv_backing.hpp"        // kv_elastic_reserve_bytes / kv_elastic_mapped_bytes / kv_pages_for

// Compiled by nvcc on the board.  A plain C++ compiler can syntax-check this file too (tools/
// check_orin_probe_rules.py does, with stand-in CUDA declarations): the shim makes the launch syntax and the device
// attributes ordinary C++, so the same names, members and calls are checked on a machine with no CUDA toolkit.
#if !defined(__CUDACC__)
#define __global__
#define __device__
#define __forceinline__ inline
#define __host__
static inline void __threadfence_system() {}
static inline void __nanosleep(unsigned ns) { (void) ns; }
#define PROBE_LAUNCH(k, cfg, ...) k(__VA_ARGS__)
#else
#define PROBE_LAUNCH(k, cfg, ...) k<<<cfg>>>(__VA_ARGS__)
#endif

// ---------------------------------------------------------------- the error discipline --------------------------------
// Every call's return is checked where it is made.  Numbers printed after a failed call describe a state the driver
// never produced.
static int g_errors = 0;

static bool cu_ok(cudaError_t e, const char* what) {
    if (e == cudaSuccess) return true;
    ++g_errors;
    std::printf("CUDA ERROR  %s:%d  %s -> %s\n", __FILE__, __LINE__, what, cudaGetErrorString(e));
    return false;
}

static bool drv_ok(CUresult r, const char* what) {
    if (r == CUDA_SUCCESS) return true;
    ++g_errors;
    const char* m = nullptr;
    (void) cuGetErrorString(r, &m);
    std::printf("DRIVER ERROR  %s:%d  %s -> %s\n", __FILE__, __LINE__, what, m ? m : "no message");
    return false;
}

// A launch's own failure is reported by cudaGetLastError, not by a later sync: the sync would also carry whatever the
// kernel did, and the two need naming apart.
static bool launch_ok(const char* what) {
    const cudaError_t e = cudaGetLastError();
    if (e == cudaSuccess) return true;
    ++g_errors;
    std::printf("LAUNCH ERROR  %s:%d  %s -> %s\n", __FILE__, __LINE__, what, cudaGetErrorString(e));
    return false;
}

// ---------------------------------------------------------------- the mailbox ------------------------------------------
// Payload and flag in separate cache lines on each side: a reader that saw the flag must not be able to read a payload
// from an older round and still match.  The device's counters are plain stores written once, after its rounds are
// done (or after it gave up), and the host reads them only after cudaDeviceSynchronize returned - copying them into
// locals BEFORE the page is released, because reading box->... after cudaFreeHost(box) reads memory the allocator may
// already have handed to someone else.
struct Mailbox {
    alignas(64) volatile unsigned long long dev_payload;      // device -> host
    alignas(64) volatile unsigned long long dev_flag;
    alignas(64) volatile unsigned long long host_payload;     // host -> device
    alignas(64) volatile unsigned long long host_flag;
    alignas(64) volatile unsigned long long dev_rounds_done;
    alignas(64) volatile unsigned long long dev_payload_mismatch;
    alignas(64) volatile unsigned long long dev_ack_mismatch;
    alignas(64) volatile unsigned long long dev_timeouts;
};

// The payload a round must carry.  __host__ __device__ on purpose: both sides compute it.  A helper only one side may
// call is how a probe ends up calling a host function from a kernel, which is a compile error on the board and a
// silent failure nowhere else.
__host__ __device__ inline unsigned long long probe_mix(unsigned long long v) {
    v += 0x9e3779b97f4a7c15ull;
    unsigned long long z = v;
    z = (z ^ (z >> 30)) * 0xbf58476d1ce4e5b9ull;
    z = (z ^ (z >> 27)) * 0x94d049bb133111ebull;
    return z ^ (z >> 31);
}

// ---------------------------------------------------------------- the kernel side -----------------------------------------
// Device code calls nothing that is host-only: no strata_cpu_pause() (host inline assembly), no own.hpp template
// (host atomics), no strata_load_fence / strata_store_fence.  Its pause is __nanosleep, a device instruction.
struct DevResult {
    unsigned long long rounds_done = 0, payload_mismatch = 0, ack_mismatch = 0, timeouts = 0;
};

__device__ void doorbell_rounds(Mailbox* box, unsigned long long rounds, unsigned long long spin_limit,
                                int kernel_fence, DevResult& out) {
    for (unsigned long long r = 1; r <= rounds; ++r) {
        // Publish device -> host: payload, fence, then the flag that announces it.  With the fence the payload is
        // ordered ahead of the flag at system scope; without it the two stores are just two stores.
        if (kernel_fence) __threadfence_system();
        box->dev_payload = probe_mix(r);
        if (kernel_fence) __threadfence_system();
        box->dev_flag = r;

        // Wait for this round's acknowledgement, bounded: a lost handshake ends the run instead of hanging it.
        unsigned long long seen = 0;
        bool timed_out = true;
        for (unsigned long long s = 0; s < spin_limit; ++s) {
            seen = box->host_flag;
            if (seen != 0) { timed_out = false; break; }
            __nanosleep(200);
        }
        if (timed_out) {
            ++out.timeouts;
            out.rounds_done = r - 1;
            return;
        }
        if (seen != r) {                                  // a flag ahead of its round: not the run that was asked for
            ++out.ack_mismatch;
            out.rounds_done = r - 1;
            return;
        }
        if (kernel_fence) __threadfence_system();         // the flag was seen; now the payload it announced
        const unsigned long long ack = box->host_payload;
        if (ack != probe_mix(r)) ++out.ack_mismatch;
        out.rounds_done = r;
    }
}

__global__ void doorbell_kernel(Mailbox* box, unsigned long long rounds, unsigned long long spin_limit,
                                int kernel_fence) {
    DevResult res;
    doorbell_rounds(box, rounds, spin_limit, kernel_fence, res);
    __threadfence_system();                                // the totals as a set, after the rounds they describe
    box->dev_rounds_done = res.rounds_done;
    box->dev_payload_mismatch = res.payload_mismatch;
    box->dev_ack_mismatch = res.ack_mismatch;
    box->dev_timeouts = res.timeouts;
    __threadfence_system();
}

// A kernel that writes a pattern through a freshly mapped range and reads its own writes back.  "Mapping succeeded"
// is not the same statement as "the device that was given access can use it".  No __syncthreads(): each thread reads
// the word it wrote, so nothing here depends on a barrier across a divergent return.
__global__ void pattern_kernel(unsigned* p, unsigned long long n, unsigned seed, unsigned* bad) {
    const unsigned long long i = blockIdx.x * (unsigned long long) blockDim.x + threadIdx.x;
    if (i >= n) return;
    const unsigned want = seed * 2654435761u + (unsigned) i;
    p[i] = want;
    if (p[i] != want) (*bad)++;                            // `bad` is device memory (cudaMalloc'd), not host-mapped
}

// ---------------------------------------------------------------- host helpers -------------------------------------------
static long long read_meminfo_field(const char* field) {
    FILE* f = std::fopen("/proc/meminfo", "r");
    if (f == nullptr) return -1;
    char line[256];
    long long kb = -1;
    const size_t len = std::strlen(field);
    while (std::fgets(line, sizeof(line), f) != nullptr) {
        if (std::strncmp(line, field, len) == 0) {
            kb = std::strtoll(line + len, nullptr, 10);
            break;
        }
    }
    std::fclose(f);
    return kb;
}

static void print_memory(const char* at) {
    size_t free_b = 0, total_b = 0;
    if (!cu_ok(cudaMemGetInfo(&free_b, &total_b), "cudaMemGetInfo")) return;
    const long long avail = read_meminfo_field("MemAvailable:");
    const long long total_kb = read_meminfo_field("MemTotal:");
    std::printf("  %-16s cudaMemGetInfo free %.2f GiB of %.2f GiB   MemAvailable %.2f GiB   MemTotal %.2f GiB\n",
                at, (double) free_b / 1073741824.0, (double) total_b / 1073741824.0,
                avail >= 0 ? (double) avail / 1048576.0 : -1.0,
                total_kb >= 0 ? (double) total_kb / 1048576.0 : -1.0);
}

// ---------------------------------------------------------------- the doorbell run ----------------------------------------
struct Variant {
    const char* name;
    int kernel_fence;      // the kernel orders its publishes with __threadfence_system()
    int host_barrier;      // the host publishes/spins through own.hpp's store_release / load_acquire
    const char* what_it_tests;
};

static const Variant VARIANTS[] = {
    {"barriers",        1, 1, "production: own.hpp's barriers on the host, __threadfence_system() in the kernel"},
    {"no-host-barrier", 1, 0, "control: the host uses plain __atomic_* alone - what own.hpp did on aarch64 before this branch"},
    {"no-kernel-fence", 0, 1, "control: the kernel's __threadfence_system() removed, the host barriers kept"},
    {"plain",           0, 0, "control: neither barrier"},
};

struct DoorbellResult {
    const char* variant = "";
    unsigned long long rounds = 0, host_payload_mismatch = 0, host_timeouts = 0;
    unsigned long long dev_rounds_done = 0, dev_payload_mismatch = 0, dev_ack_mismatch = 0, dev_timeouts = 0;
    bool launch_failed = false, sync_failed = false, map_failed = false;
    bool clean() const {
        return !launch_failed && !sync_failed && !map_failed &&
               host_payload_mismatch == 0 && host_timeouts == 0 &&
               dev_payload_mismatch == 0 && dev_ack_mismatch == 0 && dev_timeouts == 0 &&
               dev_rounds_done == rounds;
    }
};

static DoorbellResult run_doorbell(int variant_index, unsigned long long rounds, unsigned long long spin_limit) {
    const Variant& v = VARIANTS[variant_index];
    DoorbellResult out;
    out.variant = v.name;
    out.rounds = rounds;

    Mailbox* box = nullptr;
    if (!cu_ok(cudaHostAlloc(reinterpret_cast<void**>(&box), sizeof(Mailbox), cudaHostAllocMapped),
               "cudaHostAlloc of the mailbox page")) { out.map_failed = true; return out; }
    std::memset(reinterpret_cast<char*>(box), 0, sizeof(Mailbox));
    Mailbox* dev_box = nullptr;
    if (!cu_ok(cudaHostGetDevicePointer(reinterpret_cast<void**>(&dev_box), box, 0), "cudaHostGetDevicePointer")) {
        out.map_failed = true;
        (void) cudaFreeHost(box);
        return out;
    }

    (void) cudaGetLastError();                                  // nothing of this run's errors is left over
    PROBE_LAUNCH(doorbell_kernel, dim3(1, 1, 1), dev_box, rounds, spin_limit, v.kernel_fence);
    if (!launch_ok(v.name)) out.launch_failed = true;

    const auto deadline = std::chrono::steady_clock::now() + std::chrono::minutes(5);
    unsigned long long host_rounds_done = 0;
    for (unsigned long long r = 1; r <= rounds; ++r) {
        unsigned long long flag = 0;
        bool timed_out = true;
        for (unsigned long long s = 0; s < spin_limit; ++s) {
            flag = v.host_barrier ? strata::hy4_flash::own::load_acquire(&box->dev_flag)
                                  : __atomic_load_n(&box->dev_flag, __ATOMIC_ACQUIRE);
            if (flag != 0) { timed_out = false; break; }
            strata_cpu_pause();
            if ((s & 0xfffff) == 0xfffff && std::chrono::steady_clock::now() > deadline) break;
        }
        if (timed_out) { ++out.host_timeouts; break; }
        if (flag != r) { ++out.host_payload_mismatch; break; }   // a flag ahead of its round

        // The flag announced round r, so the payload that arrives must be round r's payload.  Reading it after the
        // spin, through the same acquire the engine uses, is the point of the test.
        const unsigned long long payload = v.host_barrier
            ? strata::hy4_flash::own::load_acquire(&box->dev_payload)
            : __atomic_load_n(&box->dev_payload, __ATOMIC_ACQUIRE);
        if (payload != probe_mix(r)) ++out.host_payload_mismatch;

        // Acknowledge the round: payload, then the flag that announces it.
        if (v.host_barrier) strata::hy4_flash::own::store_release(&box->host_payload, probe_mix(r));
        else __atomic_store_n(&box->host_payload, probe_mix(r), __ATOMIC_RELEASE);
        if (v.host_barrier) strata::hy4_flash::own::store_release(&box->host_flag, r);
        else __atomic_store_n(&box->host_flag, r, __ATOMIC_RELEASE);
        host_rounds_done = r;
    }

    // If the host gave up early the kernel is still waiting for acks it will never get; publish the rest so the run
    // ends the same way from both sides.  (The kernel's own spin limit bounds it either way.)
    for (unsigned long long r = host_rounds_done + 1; r <= rounds; ++r) {
        if (v.host_barrier) strata::hy4_flash::own::store_release(&box->host_payload, probe_mix(r));
        else __atomic_store_n(&box->host_payload, probe_mix(r), __ATOMIC_RELEASE);
        if (v.host_barrier) strata::hy4_flash::own::store_release(&box->host_flag, r);
        else __atomic_store_n(&box->host_flag, r, __ATOMIC_RELEASE);
    }

    const cudaError_t se = cudaDeviceSynchronize();
    if (se != cudaSuccess) {
        out.sync_failed = true;
        ++g_errors;
        std::printf("CUDA ERROR  %s:%d  cudaDeviceSynchronize after the %s run -> %s\n", __FILE__, __LINE__, v.name,
                    cudaGetErrorString(se));
    } else {
        // Read the device's counters here: the sync returned, into locals, before the page is released.
        out.dev_rounds_done = box->dev_rounds_done;
        out.dev_payload_mismatch = box->dev_payload_mismatch;
        out.dev_ack_mismatch = box->dev_ack_mismatch;
        out.dev_timeouts = box->dev_timeouts;
    }
    (void) cudaFreeHost(box);                                    // nothing reads the mailbox after this line
    return out;
}

static void report_doorbell(const DoorbellResult& d, const Variant& v) {
    std::printf("  %-16s %llu rounds: device completed %llu | host: payload mismatches %llu, timeouts %llu | "
                "device: payload %llu, ack %llu, timeouts %llu  [%s]%s\n",
                d.variant, d.rounds, d.dev_rounds_done, d.host_payload_mismatch, d.host_timeouts,
                d.dev_payload_mismatch, d.dev_ack_mismatch, d.dev_timeouts, v.what_it_tests,
                d.clean() ? "  clean" : "  detected");
}

// ---------------------------------------------------------------- the backing measurement -----------------------------------
struct BackingReport {
    bool ran = false;
    size_t total = 0, chunk = 0, chunks = 0;
    double total_ms = 0.0, per_chunk_ms = 0.0;
    long long free_before = 0, free_after = 0, free_released = 0;
    long long avail_before = 0, avail_after = 0, avail_released = 0;
    bool verified = false;
};

static bool measure_backing(int device, size_t total_bytes, BackingReport& rep) {
    CUmemAllocationProp prop = {};
    prop.type = CU_MEM_ALLOCATION_TYPE_PINNED;
    prop.location.type = CU_MEM_LOCATION_TYPE_DEVICE;
    prop.location.id = device;

    size_t gran = 0;
    if (!drv_ok(cuMemGetAllocationGranularity(&gran, &prop, CU_MEM_ALLOC_GRANULARITY_RECOMMENDED),
                "cuMemGetAllocationGranularity")) return false;
    rep.chunk = gran ? gran : (2u << 20);
    if (rep.chunk == 0 || rep.chunk > total_bytes) rep.chunk = total_bytes;
    rep.total = total_bytes;
    rep.chunks = (total_bytes + rep.chunk - 1) / rep.chunk;

    CUdeviceptr va = 0;
    if (!drv_ok(cuMemAddressReserve(&va, rep.chunks * rep.chunk, rep.chunk, 0, 0), "cuMemAddressReserve")) return false;

    print_memory("before mapping");
    size_t fb = 0, tb = 0;
    if (!cu_ok(cudaMemGetInfo(&fb, &tb), "cudaMemGetInfo (before mapping)")) {
        (void) cuMemAddressFree(va, rep.chunks * rep.chunk);
        return false;
    }
    rep.free_before = (long long) fb;
    rep.avail_before = read_meminfo_field("MemAvailable:");

    std::vector<CUmemGenericAllocationHandle> handles(rep.chunks);
    size_t created = 0, mapped = 0;
    const auto t0 = std::chrono::steady_clock::now();
    for (size_t c = 0; c < rep.chunks; ++c) {
        if (!drv_ok(cuMemCreate(&handles[c], rep.chunk, &prop, 0), "cuMemCreate")) break;
        ++created;
        const CUdeviceptr at = va + c * rep.chunk;
        if (!drv_ok(cuMemMap(at, rep.chunk, 0, handles[c], 0), "cuMemMap")) break;
        CUmemAccessDesc access = {};
        access.location.type = CU_MEM_LOCATION_TYPE_DEVICE;
        access.location.id = device;
        access.flags = CU_MEM_ACCESS_FLAGS_PROT_READWRITE;
        if (!drv_ok(cuMemSetAccess(at, rep.chunk, &access, 1), "cuMemSetAccess")) break;
        mapped += rep.chunk;
    }
    const auto t1 = std::chrono::steady_clock::now();
    rep.chunks = mapped / rep.chunk;
    rep.total_ms = std::chrono::duration<double, std::milli>(t1 - t0).count();
    rep.per_chunk_ms = rep.chunks ? rep.total_ms / (double) rep.chunks : 0.0;

    bool ok = cu_ok(cudaMemGetInfo(&fb, &tb), "cudaMemGetInfo (after mapping)");
    rep.free_after = (long long) fb;
    rep.avail_after = read_meminfo_field("MemAvailable:");
    print_memory("after mapping");

    if (ok && mapped >= 4096) {
        unsigned* bad = nullptr;
        if (cu_ok(cudaMalloc(reinterpret_cast<void**>(&bad), sizeof(unsigned)), "cudaMalloc (bad-word counter)")) {
            if (cu_ok(cudaMemset(bad, 0, sizeof(unsigned)), "cudaMemset (bad-word counter)")) {
                const unsigned long long words = (unsigned long long) (mapped / sizeof(unsigned));
                const unsigned long long blocks = (words + 255) / 256;
                (void) cudaGetLastError();
                PROBE_LAUNCH(pattern_kernel, dim3((unsigned) blocks, 256, 1),
                             reinterpret_cast<unsigned*>(va), words, 12345u, bad);
                if (launch_ok("pattern_kernel") && cu_ok(cudaDeviceSynchronize(), "cudaDeviceSynchronize (pattern_kernel)")) {
                    unsigned bad_here = 0;
                    if (cu_ok(cudaMemcpy(&bad_here, bad, sizeof(unsigned), cudaMemcpyDeviceToHost),
                              "cudaMemcpy (bad-word counter)") && bad_here == 0) {
                        unsigned head[64] = {0};
                        const unsigned want0 = 12345u * 2654435761u;
                        if (cu_ok(cudaMemcpy(head, reinterpret_cast<void*>(va), sizeof(head), cudaMemcpyDeviceToHost),
                                  "cudaMemcpy (pattern read-back)")) {
                            rep.verified = true;
                            for (int i = 0; i < 64; ++i)
                                if (head[i] != want0 + (unsigned) i) { rep.verified = false; break; }
                        }
                    }
                }
            }
            (void) cudaFree(bad);
        }
    }

    for (size_t c = 0; c < created; ++c) {
        if (c < rep.chunks) (void) cuMemUnmap(va + c * rep.chunk, rep.chunk);
        (void) cuMemRelease(handles[c]);
    }
    (void) cuMemAddressFree(va, rep.chunks ? rep.chunks * rep.chunk : total_bytes);
    if (!cu_ok(cudaDeviceSynchronize(), "cudaDeviceSynchronize (after unmapping)")) return false;
    if (!cu_ok(cudaMemGetInfo(&fb, &tb), "cudaMemGetInfo (after release)")) return false;
    rep.free_released = (long long) fb;
    rep.avail_released = read_meminfo_field("MemAvailable:");
    print_memory("after release");
    rep.ran = true;
    return ok;
}

// ---------------------------------------------------------------- the K/V growth measurement ------------------------------
// The engine's arithmetic, on this board.  Every size below comes from include/strata/core/kv_backing.hpp -
// kv_pages_for, kv_elastic_reserve_bytes, kv_elastic_mapped_bytes - the same code src/core/layer.cpp uses to lay the
// elastic pools out and src/core/mem_admission.cpp uses to price a start, so the figures printed here are the figures
// the admission ledger charged, not a look-alike written for the probe.  Each pool is mapped as a contiguous prefix
// of its reserved range (the byte and chunk counts are the header's; the addresses are the probe's), and the release
// order is the one the CUDA guards require: unmap every chunk, release every physical handle, then free the address.
struct GrowthStep {
    long long cells = 0;
    unsigned long long want = 0, added = 0;    // what the arithmetic says should be mapped, what this step mapped
    size_t chunks = 0;
    double ms = 0.0;
    long long free_before = 0, free_after = 0, avail_before = 0, avail_after = 0;
    bool touched = false;
};

struct GrowthReport {
    bool ran = false;
    unsigned long long reserve_one = 0, mapped_one = 0;   // one pool, at --kv-cells
    unsigned long long gran = 0;
    long long slots = 0, cells_init = 0, cells_max = 0;
    int sessions = 0;
    std::vector<GrowthStep> steps;
    bool verified = false;
    long long avail_released = 0, free_released = 0;
};

/// The sequence --kv-grow walks: the first mapping, then doubling until the context is reached.
static std::vector<long long> growth_sequence(long long cells_init, long long cells_max) {
    std::vector<long long> cells;
    long long c = cells_init > 0 ? cells_init : 1;
    for (;;) {
        cells.push_back(c);
        if (c >= cells_max) break;
        c = (c > cells_max / 2) ? cells_max : c * 2;
    }
    return cells;
}

static bool measure_kv_growth(int device, const strata::kernels::QsaShapes& sh, int fmt, long long cells_init,
                              long long cells_max, int sessions, unsigned long long gran, GrowthReport& rep) {
    rep.cells_init = cells_init; rep.cells_max = cells_max; rep.sessions = sessions; rep.gran = gran;
    const long long slots = strata::core::kv_pages_for(cells_max, sh.page_size);   // the page slots a full context needs
    rep.slots = slots;
    bool wrapped = false;
    rep.reserve_one = strata::core::kv_elastic_reserve_bytes(sh, slots, fmt, gran, &wrapped);
    if (wrapped || rep.reserve_one == 0) {
        std::printf("  the reservation for %lld page slots would wrap or is empty: nothing measured\n", slots);
        return false;
    }
    rep.mapped_one = strata::core::kv_elastic_mapped_bytes(sh, cells_max, slots, fmt, gran, &wrapped);
    if (wrapped) { std::printf("  the mapped figure for %lld cells would wrap: nothing measured\n", cells_max); return false; }

    CUmemAllocationProp prop = {};
    prop.type = CU_MEM_ALLOCATION_TYPE_PINNED;
    prop.location.type = CU_MEM_LOCATION_TYPE_DEVICE;
    prop.location.id = device;

    const std::vector<long long> seq = growth_sequence(cells_init, cells_max);
    print_memory("before the growth measurement");
    bool ok = true;
    for (int s = 0; s < sessions && ok; ++s) {
        CUdeviceptr va = 0;
        if (!drv_ok(cuMemAddressReserve(&va, rep.reserve_one, gran ? (size_t) gran : 0, 0, 0),
                    "cuMemAddressReserve (K/V growth)")) break;
        std::vector<CUmemGenericAllocationHandle> handles;
        std::vector<CUdeviceptr> at_of;
        std::vector<size_t> size_of;
        unsigned long long mapped = 0;      // bytes mapped so far in this pool
        for (size_t si = 0; si < seq.size() && ok; ++si) {
            const long long cells = seq[si];
            const unsigned long long want = strata::core::kv_elastic_mapped_bytes(sh, cells, slots, fmt, gran, &wrapped);
            if (wrapped || want < mapped) {
                std::printf("  step at %lld cells: the header's arithmetic reported %llu after %llu - a decrease or a wrap\n",
                            cells, want, mapped);
                ok = false; break;
            }
            GrowthStep st;
            st.cells = cells; st.want = want;
            size_t fb = 0, tb = 0;
            if (cu_ok(cudaMemGetInfo(&fb, &tb), "cudaMemGetInfo (before a growth step)")) st.free_before = (long long) fb;
            st.avail_before = read_meminfo_field("MemAvailable:");
            const unsigned long long from = mapped;
            const auto t0 = std::chrono::steady_clock::now();
            bool step_ok = true;
            while (mapped < want) {
                const size_t take = gran ? (size_t) std::min<unsigned long long>(gran, want - mapped)
                                         : (size_t) (want - mapped);
                if (take == 0) { step_ok = false; break; }
                CUmemGenericAllocationHandle h = 0;
                if (!drv_ok(cuMemCreate(&h, take, &prop, 0), "cuMemCreate (K/V growth)")) { step_ok = false; break; }
                const CUdeviceptr at = va + mapped;
                if (!drv_ok(cuMemMap(at, take, 0, h, 0), "cuMemMap (K/V growth)")) { (void) cuMemRelease(h); step_ok = false; break; }
                CUmemAccessDesc access = {};
                access.location.type = CU_MEM_LOCATION_TYPE_DEVICE;
                access.location.id = device;
                access.flags = CU_MEM_ACCESS_FLAGS_PROT_READWRITE;
                if (!drv_ok(cuMemSetAccess(at, take, &access, 1), "cuMemSetAccess (K/V growth)")) {
                    (void) cuMemUnmap(at, take); (void) cuMemRelease(h); step_ok = false; break;
                }
                handles.push_back(h); at_of.push_back(at); size_of.push_back(take);
                mapped += take; ++st.chunks;
            }
            const auto t1 = std::chrono::steady_clock::now();
            st.ms = std::chrono::duration<double, std::milli>(t1 - t0).count();
            st.added = mapped - from;
            // Write the newly mapped region with the kernel, and count on the device any word that is not what the
            // pattern says it should be: "the mapping succeeded" is a driver answer, "the memory is there and holds
            // what was written to it" is a board answer.
            if (step_ok && st.added >= 4096) {
                unsigned* bad = nullptr;
                if (cu_ok(cudaMalloc(reinterpret_cast<void**>(&bad), sizeof(unsigned)), "cudaMalloc (growth bad-word counter)")) {
                    if (cu_ok(cudaMemset(bad, 0, sizeof(unsigned)), "cudaMemset (growth bad-word counter)")) {
                        const unsigned long long words = (unsigned long long) (st.added / sizeof(unsigned));
                        const unsigned long long blocks = (words + 255) / 256;
                        (void) cudaGetLastError();
                        PROBE_LAUNCH(pattern_kernel, dim3((unsigned) blocks, 256, 1),
                                     reinterpret_cast<unsigned*>(va + from), words, (unsigned) (12345 + cells), bad);
                        if (launch_ok("pattern_kernel (growth)") &&
                            cu_ok(cudaDeviceSynchronize(), "cudaDeviceSynchronize (pattern_kernel (growth))")) {
                            unsigned bad_here = 0;
                            if (cu_ok(cudaMemcpy(&bad_here, bad, sizeof(unsigned), cudaMemcpyDeviceToHost),
                                      "cudaMemcpy (growth bad-word counter)") && bad_here == 0) st.touched = true;
                        }
                    }
                    (void) cudaFree(bad);
                }
            }
            if (cu_ok(cudaMemGetInfo(&fb, &tb), "cudaMemGetInfo (after a growth step)")) st.free_after = (long long) fb;
            st.avail_after = read_meminfo_field("MemAvailable:");
            rep.steps.push_back(st);
            if (!step_ok) ok = false;
        }
        // Read back the first words of the pool: the first step wrote them, so this checks the pattern the kernel
        // was asked to put there against what the board gives back after all the steps.
        if (!rep.verified && mapped >= 4096 && !rep.steps.empty() && rep.steps.front().touched) {
            unsigned head[64] = {0};
            if (cu_ok(cudaMemcpy(head, reinterpret_cast<void*>(va), sizeof(head), cudaMemcpyDeviceToHost),
                      "cudaMemcpy (growth read-back)")) {
                const unsigned want0 = (unsigned) (12345 + rep.steps.front().cells) * 2654435761u;
                bool good = true;
                for (int i = 0; i < 64; ++i) if (head[i] != want0 + (unsigned) i) { good = false; break; }
                rep.verified = good;
            }
        }
        for (size_t c = 0; c < handles.size(); ++c) {
            (void) cuMemUnmap(at_of[c], size_of[c]);
            (void) cuMemRelease(handles[c]);
        }
        (void) cuMemAddressFree(va, rep.reserve_one);
    }
    if (!cu_ok(cudaDeviceSynchronize(), "cudaDeviceSynchronize (after the growth measurement)")) ok = false;
    size_t fb = 0, tb = 0;
    if (cu_ok(cudaMemGetInfo(&fb, &tb), "cudaMemGetInfo (after the growth measurement)")) rep.free_released = (long long) fb;
    rep.avail_released = read_meminfo_field("MemAvailable:");
    print_memory("after the growth measurement");
    rep.ran = true;
    return ok;
}

static bool measure_pinned(size_t bytes) {
    void* p = nullptr;
    if (!cu_ok(cudaHostAlloc(&p, bytes, cudaHostAllocMapped | cudaHostAllocPortable), "cudaHostAlloc (pinned copy)"))
        return false;
    const long long before = read_meminfo_field("MemAvailable:");
    void* dp = nullptr;
    const bool usable = cu_ok(cudaHostGetDevicePointer(&dp, p, 0), "cudaHostGetDevicePointer (pinned copy)");
    size_t fb = 0, tb = 0;
    (void) cudaMemGetInfo(&fb, &tb);
    const long long after = read_meminfo_field("MemAvailable:");
    std::printf("  pinned host copy %.2f GiB: MemAvailable %.2f GiB -> %.2f GiB (device free %.2f GiB), device pointer %s\n",
                (double) bytes / 1073741824.0, (double) before / 1048576.0, (double) after / 1048576.0,
                (double) fb / 1073741824.0, usable ? "obtained" : "FAILED");
    (void) cudaFreeHost(p);
    std::printf("  pinned host copy released: MemAvailable %.2f GiB\n", (double) read_meminfo_field("MemAvailable:") / 1048576.0);
    return usable;
}

// ---------------------------------------------------------------- main ---------------------------------------------------
int main(int argc, char** argv) {
    unsigned long long rounds = 5000, spin_limit = 40000000;   // a bounded wait: a lost handshake ends the run
    size_t backing_mib = 256, pinned_mib = 0;
    int device = 0;
    bool want_doorbell = false, want_backing = false, want_kv_growth = false;
    long long kv_cells = 262144, kv_init = 16384, kv_sessions = 2;
    unsigned long long kv_max_map_mib = 8192, kv_keep_free_mib = 4096;
    int kv_fmt = strata::kernels::kKvInt8;
    std::string only_variant;

    for (int i = 1; i < argc; ++i) {
        const std::string a = argv[i];
        auto need_value = [&](const char* what) -> long long {
            if (i + 1 >= argc) { std::printf("REFUSED: %s needs a value\n", what); std::exit(2); }
            const long long v = std::strtoll(argv[++i], nullptr, 10);
            if (v <= 0) { std::printf("REFUSED: %s must be a positive number, got %s\n", what, argv[i]); std::exit(2); }
            return v;
        };
        if (a == "--all") { want_doorbell = true; want_backing = true; }
        else if (a == "--doorbell") want_doorbell = true;
        else if (a == "--backing") want_backing = true;
        else if (a == "--rounds") rounds = (unsigned long long) need_value("--rounds");
        else if (a == "--spin-limit") spin_limit = (unsigned long long) need_value("--spin-limit");
        else if (a == "--backing-mib") backing_mib = (size_t) need_value("--backing-mib");
        else if (a == "--pinned-mib") pinned_mib = (size_t) need_value("--pinned-mib");
        else if (a == "--device") device = (int) need_value("--device");
        else if (a == "--variant") { if (i + 1 >= argc) { std::printf("REFUSED: --variant needs a name\n"); return 2; } only_variant = argv[++i]; want_doorbell = true; }
        else if (a == "--kv-growth") want_kv_growth = true;
        else if (a == "--kv-cells") kv_cells = need_value("--kv-cells");
        else if (a == "--kv-init") kv_init = need_value("--kv-init");
        else if (a == "--kv-sessions") kv_sessions = need_value("--kv-sessions");
        else if (a == "--kv-max-map-mib") kv_max_map_mib = (unsigned long long) need_value("--kv-max-map-mib");
        else if (a == "--kv-keep-free-mib") kv_keep_free_mib = (unsigned long long) need_value("--kv-keep-free-mib");
        else if (a == "--kv-format") {
            if (i + 1 >= argc) { std::printf("REFUSED: --kv-format needs a name\n"); return 2; }
            const std::string f = argv[++i];
            if (f == "f16") kv_fmt = strata::kernels::kKvF16;
            else if (f == "int8") kv_fmt = strata::kernels::kKvInt8;
            else if (f == "q4") kv_fmt = strata::kernels::kKvQ4;
            else if (f == "hybrid") kv_fmt = strata::kernels::kKvHybrid;
            else { std::printf("REFUSED: --kv-format must be f16, int8, q4 or hybrid, got %s\n", f.c_str()); return 2; }
        }
        else if (a == "--help") {
            std::printf("orin_device_probe [--all] [--doorbell [--variant NAME] [--rounds N] [--spin-limit N]]\n"
                        "                  [--backing [--backing-mib N] [--pinned-mib N]] [--device N]\n"
                        "                  [--kv-growth [--kv-cells N] [--kv-init N] [--kv-sessions N]\n"
                        "                              [--kv-format f16|int8|q4|hybrid] [--kv-max-map-mib N]\n"
                        "                              [--kv-keep-free-mib N]]\n"
                        "variants: barriers | no-host-barrier | no-kernel-fence | plain\n"
                        "exit 0 = conclusive, 3 = inconclusive (no control detected), 2 = refused, 1 = a CUDA/driver error\n");
            return 0;
        } else { std::printf("REFUSED: unknown argument %s\n", a.c_str()); return 2; }
    }
    if (!want_doorbell && !want_backing) { want_doorbell = true; want_backing = true; }

    if (!cu_ok(cudaSetDevice(device), "cudaSetDevice")) return 1;
    std::printf("orin_device_probe: the board's own answers, read from the driver, no model\n");

    int integrated = -1;
    const cudaError_t ie = cudaDeviceGetAttribute(&integrated, cudaDevAttrIntegrated, device);
    if (ie != cudaSuccess) {
        std::printf("  cudaDevAttrIntegrated: NO ANSWER (%s)  -> the shared-pool question is unanswered; the engine is\n"
                    "    told outright with STRATA_MEM_UNIFIED=1|0, and STRATA_MEM_ADMIT=strict refuses to price it\n",
                    cudaGetErrorString(ie));
        (void) cudaGetLastError();
    } else {
        std::printf("  cudaDevAttrIntegrated: %s\n", integrated ? "1 - this GPU's memory IS the system's RAM"
                                                                : "0 - this card has its own memory");
    }
    cudaDeviceProp p = {};
    if (!cu_ok(cudaGetDeviceProperties(&p, device), "cudaGetDeviceProperties")) return 1;
    std::printf("  device %d: %s, sm_%d%d, %zu MiB visible, %d MB L2, %d SMs\n",
                device, p.name, p.major, p.minor, p.totalGlobalMem / 1048576, (int) (p.l2CacheSize / 1048576),
                p.multiProcessorCount);
    print_memory("at start");

    CUmemAllocationProp gp = {};
    gp.type = CU_MEM_ALLOCATION_TYPE_PINNED;
    gp.location.type = CU_MEM_LOCATION_TYPE_DEVICE;
    gp.location.id = device;
    size_t gran = 0;
    if (drv_ok(cuMemGetAllocationGranularity(&gran, &gp, CU_MEM_ALLOC_GRANULARITY_RECOMMENDED),
               "cuMemGetAllocationGranularity"))
        std::printf("  cuMemGetAllocationGranularity (recommended): %llu bytes (%.2f MiB)\n",
                    (unsigned long long) gran, (double) gran / 1048576.0);

    int exit_code = 0;
    bool any_clean = false, any_detected = false;

    if (want_doorbell) {
        std::printf("\n-- mapped-memory doorbells: %llu rounds each direction, spin limit %llu --\n", rounds, spin_limit);
        for (int vi = 0; vi < (int) (sizeof(VARIANTS) / sizeof(VARIANTS[0])); ++vi) {
            if (!only_variant.empty() && only_variant != VARIANTS[vi].name) continue;
            const DoorbellResult d = run_doorbell(vi, rounds, spin_limit);
            report_doorbell(d, VARIANTS[vi]);
            if (d.launch_failed || d.sync_failed || d.map_failed) { exit_code = 1; continue; }
            if (d.clean()) any_clean = true;
            if (!d.clean()) any_detected = true;
            if (std::strcmp(d.variant, "barriers") == 0 && (d.host_timeouts || d.dev_timeouts)) {
                std::printf("  the production variant did not complete its handshake: a wait that timed out is a failure,\n"
                            "    not a result about ordering\n");
                exit_code = 2;
            }
        }
        const bool conclusive = any_clean && any_detected;
        std::printf("  verdict: %s\n",
                    exit_code == 1 ? "ERROR - a call failed; the numbers after it describe a state the driver did not produce"
                    : conclusive ? "CONCLUSIVE - a control with a barrier removed was detected, so the clean production "
                                   "variant means what it is claimed to mean"
                    : "INCONCLUSIVE - every variant completed cleanly, including the ones with a barrier removed: this "
                      "probe cannot see a missing barrier, and the barrier claim stays unproven");
        if (exit_code == 0 && !conclusive) exit_code = 3;
    }

    if (want_backing) {
        const long long avail_kb = read_meminfo_field("MemAvailable:");
        const long long want_kb = (long long) (backing_mib + pinned_mib) * 1024;
        if (avail_kb < 0) {
            std::printf("\n-- backing measurement REFUSED: /proc/meminfo did not answer, so the board's budget is unknown --\n");
            if (exit_code == 0) exit_code = 2;
        } else if (want_kb + 512 * 1024 > avail_kb) {
            std::printf("\n-- backing measurement REFUSED: %zu MiB%s would leave less than 512 MiB of the %lld MiB "
                        "MemAvailable this board reports.  Ask for less (--backing-mib) or run when the board has room --\n",
                        backing_mib, pinned_mib ? " plus the pinned copy" : "", avail_kb / 1024);
            if (exit_code == 0) exit_code = 2;
        } else {
            std::printf("\n-- backing: %zu MiB mapped in the board's own chunks, timed, then released --\n", backing_mib);
            BackingReport rep;
            if (!measure_backing(device, backing_mib * 1024ull * 1024ull, rep)) {
                std::printf("  the backing measurement did not complete; see the errors above\n");
                exit_code = 1;
            } else {
                std::printf("  %zu chunks of %.2f MiB in %.0f ms: %.3f ms per chunk (%.2f GiB/s)\n",
                            rep.chunks, (double) rep.chunk / 1048576.0, rep.total_ms, rep.per_chunk_ms,
                            rep.total_ms > 0 ? ((double) rep.chunks * (double) rep.chunk / 1073741824.0) /
                                               (rep.total_ms / 1000.0) : 0.0);
                std::printf("  device free %.2f -> %.2f GiB (delta %+.2f GiB); MemAvailable %.2f -> %.2f GiB (delta %+.2f GiB)%s\n",
                            (double) rep.free_before / 1073741824.0, (double) rep.free_after / 1073741824.0,
                            (double) (rep.free_after - rep.free_before) / 1073741824.0,
                            (double) rep.avail_before / 1048576.0, (double) rep.avail_after / 1048576.0,
                            (double) (rep.avail_after - rep.avail_before) / 1048576.0,
                            rep.avail_after < rep.avail_before
                                ? "  [the mapped device chunks came out of host memory too]"
                                : "  [MemAvailable did not move: on this board mapped device backing did not consume host memory]");
                std::printf("  after release: device free %.2f GiB, MemAvailable %.2f GiB\n",
                            (double) rep.free_released / 1073741824.0, (double) rep.avail_released / 1048576.0);
                std::printf("  the device wrote and re-read the mapped range: %s\n", rep.verified ? "verified" : "NOT verified");
                if (!rep.verified && exit_code == 0) exit_code = 1;
            }
            if (pinned_mib && !measure_pinned(pinned_mib * 1024ull * 1024ull) && exit_code == 0) exit_code = 1;
        }
    }

    if (want_kv_growth) {
        // The sizes are the engine's, taken from the header the engine lays its pools out with.  Nothing is allocated
        // before the request is priced against the arithmetic and against what the board says it has.
        const strata::core::ModelGeometry& g = strata::core::kCompiledGeometry;
        const strata::kernels::QsaShapes sh = strata::core::qsa_shapes(g);
        std::printf("\n-- K/V growth: %s geometry (%lld layers, full attention every %lldth, %lld KV heads, head_dim %lld, "
                    "page_size %lld), format %s --\n", strata::core::kGeometryName, (long long) g.n_layers,
                    (long long) g.qsa_interval, (long long) sh.n_head_kv, (long long) sh.head_dim,
                    (long long) sh.page_size,
                    kv_fmt == strata::kernels::kKvInt8 ? "int8" : kv_fmt == strata::kernels::kKvQ4 ? "q4"
                    : kv_fmt == strata::kernels::kKvHybrid ? "hybrid" : "f16");
        std::printf("  one K/V pool, one page: %llu B; a cell across all KV heads: %llu B (the host copy's width, "
                    "kv_host_block_bytes)\n", (unsigned long long) (sh.n_head_kv * sh.page_size * sh.head_dim),
                    (unsigned long long) strata::core::kv_host_block_bytes(sh, kv_fmt));
        if (gran == 0) std::printf("  cuMemGetAllocationGranularity did not answer; chunks will be the whole request\n");
        bool wrapped = false;
        const long long slots = strata::core::kv_pages_for(kv_cells, sh.page_size);
        const unsigned long long reserve_one = strata::core::kv_elastic_reserve_bytes(sh, slots, kv_fmt, gran, &wrapped);
        const unsigned long long mapped_one = strata::core::kv_elastic_mapped_bytes(sh, kv_cells, slots, kv_fmt, gran, &wrapped);
        const unsigned long long init_one = strata::core::kv_elastic_mapped_bytes(sh, kv_init, slots, kv_fmt, gran, &wrapped);
        if (wrapped || reserve_one == 0 || mapped_one == 0) {
            std::printf("  REFUSED: the arithmetic for %lld cells / %lld page slots wrapped or came out empty\n",
                        kv_cells, slots);
            if (exit_code == 0) exit_code = 2;
        } else {
            const unsigned long long plan_map = mapped_one * (unsigned long long) kv_sessions;
            const unsigned long long plan_va = reserve_one * (unsigned long long) kv_sessions;
            std::printf("  what the ledger's arithmetic asks for: %lld sessions of %lld cells\n", kv_sessions, kv_cells);
            std::printf("    mapped now (--kv-grow's first %lld cells): %.3f GiB a session, %.3f GiB for %lld\n",
                        kv_init, (double) init_one / 1073741824.0, (double) plan_map / 1073741824.0 * ((double) init_one / (double) mapped_one), kv_sessions);
            std::printf("    mapped at the full context: %.6f GiB a session, %.6f GiB for %lld\n",
                        (double) mapped_one / 1073741824.0, (double) plan_map / 1073741824.0, kv_sessions);
            std::printf("    address space reserved (not memory): %.6f GiB a session, %.6f GiB for %lld\n",
                        (double) reserve_one / 1073741824.0, (double) plan_va / 1073741824.0, kv_sessions);
            const long long avail_kb = read_meminfo_field("MemAvailable:");
            const unsigned long long cap_bytes = kv_max_map_mib * 1024ull * 1024ull;
            if (plan_map > cap_bytes) {
                std::printf("  REFUSED: %lld sessions at %lld cells would map %.3f GiB, more than --kv-max-map-mib "
                            "(%llu MiB) allows.  Nothing was allocated.\n", kv_sessions, kv_cells,
                            (double) plan_map / 1073741824.0, kv_max_map_mib);
                if (exit_code == 0) exit_code = 2;
            } else if (avail_kb < 0) {
                std::printf("  REFUSED: /proc/meminfo did not answer, so this request cannot be checked against the "
                            "board's budget.  Nothing was allocated.\n");
                if (exit_code == 0) exit_code = 2;
            } else if ((long long) plan_map + (long long) kv_keep_free_mib * 1024ll * 1024ll > avail_kb * 1024ll) {
                std::printf("  REFUSED: %lld sessions at %lld cells would map %.3f GiB of the %lld MiB MemAvailable "
                            "this board reports, leaving less than the %llu MiB --kv-keep-free-mib asks for.  Nothing "
                            "was allocated.\n", kv_sessions, kv_cells, (double) plan_map / 1073741824.0,
                            avail_kb / 1024, kv_keep_free_mib);
                if (exit_code == 0) exit_code = 2;
            } else {
                GrowthReport rep;
                if (!measure_kv_growth(device, sh, kv_fmt, kv_init, kv_cells, (int) kv_sessions, gran, rep)) {
                    std::printf("  the growth measurement did not complete; see the errors above\n");
                    exit_code = 1;
                } else {
                    double total_ms = 0.0;
                    size_t total_chunks = 0;
                    for (const GrowthStep& st : rep.steps) {
                        total_ms += st.ms; total_chunks += st.chunks;
                        std::printf("  %8lld cells: %6.3f GiB mapped of %6.3f GiB reserved | %zu chunks in %7.1f ms | "
                                    "device free %.2f -> %.2f GiB | MemAvailable %.2f -> %.2f GiB | written: %s\n",
                                    st.cells, (double) st.want / 1073741824.0, (double) rep.reserve_one / 1073741824.0,
                                    st.chunks, st.ms,
                                    (double) st.free_before / 1073741824.0, (double) st.free_after / 1073741824.0,
                                    (double) st.avail_before / 1048576.0, (double) st.avail_after / 1048576.0,
                                    st.touched ? "yes" : "no / not checked");
                    }
                    const unsigned long long mapped_all = mapped_one * (unsigned long long) kv_sessions;
                    std::printf("  %lld sessions, %zu chunks, %.0f ms total (%.2f GiB/s of mapping): the arithmetic said "
                                "%.6f GiB mapped, the board gave %.2f GiB of device free and %.2f GiB of MemAvailable change\n",
                                kv_sessions, total_chunks, total_ms,
                                total_ms > 0 ? ((double) mapped_all / 1073741824.0) / (total_ms / 1000.0) : 0.0,
                                (double) mapped_all / 1073741824.0,
                                (double) rep.free_released / 1073741824.0, (double) rep.avail_released / 1048576.0);
                    std::printf("  growth cost, in the units a start decision needs: %.3f ms to go from %lld cells to "
                                "%lld cells per session\n", total_ms / (double) (kv_sessions ? kv_sessions : 1),
                                kv_init, kv_cells);
                    std::printf("  the mapped K/V was written by the device and read back: %s\n",
                                rep.verified ? "verified" : "NOT verified");
                    if (!rep.verified && exit_code == 0) exit_code = 1;
                }
            }
        }
    }

    if (g_errors) {
        std::printf("\n%d CUDA/driver call(s) failed: any number printed after one of them describes a state the driver "
                    "did not produce\n", g_errors);
        exit_code = 1;
    }
    std::printf("exit %d\n", exit_code);
    return exit_code;
}
