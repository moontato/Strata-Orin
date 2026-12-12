// tools/orin_device_probe.cu - the two hardware questions this branch's changes raise, asked on the board.
//
// 1. Is this device's memory the system RAM?  `cudaDevAttrIntegrated` is what src/core/expert_cache.cpp and
//    src/core/mem_admission.cpp ask, and what the shared-pool sizing and the admission decision are built on.  On an
//    Orin the answer is expected to be 1; here it is read, next to cudaMemGetInfo, the device property's own
//    `integrated` field, /proc/meminfo, and the driver's minimum allocation granularity - the chunk size an elastic
//    K/V pool maps its arrays in.
//
// 2. Do the doorbells of mapped host memory actually work in order?  include/strata/hy4flash_gguf/own.hpp now puts a
//    dmb oshst before a host store a device will read and a dmb ishld after a host spin saw a flag the device
//    raised, on aarch64 only.  A barrier is not a coherency proof, and this is the test that claim needs: a pinned,
//    device-mapped page; a kernel and the host publishing a payload and then a flag, thousands of rounds, both
//    directions; every round checks whether the payload the flag announced was the payload it should have been.  A
//    mismatch or a stale word is an out-of-order observation, not a theory.
//
//    Three variants, because a probe that can never fail proves nothing:
//      barriers         what own.hpp does now: dmb oshst then __atomic_store_n(Release); __atomic_load_n(Acquire)
//                       then dmb ishld; the kernel fencing its writes with __threadfence_system()
//      plain            what own.hpp did before: __atomic_* alone (on aarch64 stlr / ldar, the INNER shareable
//                       domain), kernel fence still in place
//      no-kernel-fence  the host side as in `barriers`, the kernel publishing with no __threadfence_system(): the
//                       control that shows whether this probe can see a missing fence at all
//
// Model-free: no weights, no tokenizer, no server, nothing started or stopped.  Build on the board:
//   nvcc -O2 -std=c++17 -arch=sm_87 -I<engine>/include -o orin_device_probe tools/orin_device_probe.cu -lcuda
#include <cuda.h>
#include <cuda_runtime.h>

#if defined(__has_include)
#  if __has_include("strata/platform/cpu_relax.hpp")
#    include "strata/platform/cpu_relax.hpp"      // the same barriers own.hpp uses: dmb oshst, dmb ishld
#    define PROBE_USES_ENGINE_FENCES 1
#  endif
#endif
#ifndef PROBE_USES_ENGINE_FENCES
#  if defined(__aarch64__)
#    define strata_store_fence() __asm__ volatile("dmb oshst" ::: "memory")
#    define strata_load_fence()  __asm__ volatile("dmb ishld" ::: "memory")
#  else
#    define strata_store_fence() __asm__ volatile("" ::: "memory")
#    define strata_load_fence()  __asm__ volatile("" ::: "memory")
#  endif
#endif

#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <ctime>
#include <string>

static const int kPayload = 16;          // words published with each flag
static const int kBody = 8;              // worker threads in the probing kernel

#if defined(__aarch64__)
static const char* kCompiledFor =
#  ifdef PROBE_USES_ENGINE_FENCES
    "aarch64, host barriers from include/strata/platform/cpu_relax.hpp (dmb oshst / dmb ishld)";
#  else
    "aarch64, host barriers spelled locally (dmb oshst / dmb ishld)";
#  endif
#else
static const char* kCompiledFor = "NOT aarch64: this is not the ARM path the change is about";
#endif

// Each worker owns its flag and its payload slice, and a flag is not in the same line as the payload it announces.
struct alignas(256) Mailbox {
    unsigned int host_flag;                 // the host bumps this after writing host_payload
    unsigned int host_payload[kPayload];
    unsigned int dev_flag[kBody];           // each worker raises its own flag, after its own payload
    unsigned int dev_payload[kBody][kPayload];
    unsigned int dev_host_timeouts;         // a worker gave up waiting for the host's flag
    unsigned int dev_host_mismatch;         // a worker read a payload that did not match the flag
    unsigned int kernel_fences;
};

static unsigned int expect_word(unsigned round, unsigned slot) { return round * 2654435761u + slot * 40503u + 11u; }

__global__ void partner(Mailbox* box, int rounds, unsigned long long spin_limit, int fence_kernel) {
    const int t = threadIdx.x;
    for (int round = 1; round <= rounds; ++round) {
        unsigned long long spins = 0;
        unsigned int seen = 0;
        do {
            seen = atomicAdd(&box->host_flag, 0u);          // the engine's kernels poll mapped host memory this way
            if (++spins > spin_limit) { atomicAdd(&box->dev_host_timeouts, 1u); return; }
        } while (seen < (unsigned) round);
        for (int i = 0; i < kPayload; ++i)
            if (box->host_payload[i] != expect_word((unsigned) round, (unsigned) i)) atomicAdd(&box->dev_host_mismatch, 1u);
        for (int i = 0; i < kPayload; ++i)
            box->dev_payload[t][i] = expect_word((unsigned) round, (unsigned) (t * kPayload + i));
        if (fence_kernel) { __threadfence_system(); atomicAdd(&box->kernel_fences, 1u); }
        atomicExch(&box->dev_flag[t], (unsigned) round);
    }
}

int main(int argc, char** argv) {
    int rounds = 5000, dev = 0, want_granularity = 1;
    std::string variant = "barriers";
    unsigned long long device_spin = 300000ull, host_spin = 3000000ull;
    for (int i = 1; i < argc; ++i) {
        const std::string a = argv[i];
        if (a == "--rounds" && i + 1 < argc) rounds = std::atoi(argv[++i]);
        else if (a == "--device" && i + 1 < argc) dev = std::atoi(argv[++i]);
        else if (a == "--variant" && i + 1 < argc) variant = argv[++i];
        else if (a == "--device-spin" && i + 1 < argc) device_spin = std::strtoull(argv[++i], nullptr, 10);
        else if (a == "--host-spin" && i + 1 < argc) host_spin = std::strtoull(argv[++i], nullptr, 10);
        else if (a == "--no-granularity") want_granularity = 0;
        else {
            std::printf("usage: orin_device_probe [--rounds N] [--device N] [--variant barriers|plain|no-kernel-fence]\n"
                        "                         [--device-spin N] [--host-spin N] [--no-granularity]\n");
            return 2;
        }
    }
    const bool host_barriers = variant != "plain";
    const int fence_kernel = variant == "no-kernel-fence" ? 0 : 1;

    std::printf("=== orin_device_probe: variant %s, %d rounds ===\n", variant.c_str(), rounds);
    std::printf("compiled for         : %s\n", kCompiledFor);

    // ---- the device and the RAM it shares ----
    int integrated = -1;
    if (cudaDeviceGetAttribute(&integrated, cudaDevAttrIntegrated, dev) != cudaSuccess)
        std::printf("cudaDevAttrIntegrated: the runtime did not answer (%s)\n", cudaGetErrorString(cudaGetLastError()));
    else
        std::printf("cudaDevAttrIntegrated: %d  %s\n", integrated,
                    integrated ? "(the device's memory IS system RAM: one pool)" : "(separate pools)");
    size_t free_b = 0, total_b = 0;
    if (cudaMemGetInfo(&free_b, &total_b) == cudaSuccess)
        std::printf("cudaMemGetInfo      : %.2f GiB free of %.2f GiB\n", free_b / 1073741824.0, total_b / 1073741824.0);
    else
        std::printf("cudaMemGetInfo      : did not answer (%s)\n", cudaGetErrorString(cudaGetLastError()));
    cudaDeviceProp prop{};
    if (cudaGetDeviceProperties(&prop, dev) == cudaSuccess)
        std::printf("device              : %s, sm_%d%d, prop.integrated=%d\n", prop.name, prop.major, prop.minor,
                    prop.integrated);
    else
        std::printf("device              : cudaGetDeviceProperties did not answer\n");
    if (want_granularity) {
        if (cuInit(0) == CUDA_SUCCESS) {
            CUmemAllocationProp gp{};
            gp.type = CU_MEM_ALLOCATION_TYPE_PINNED;
            gp.location.type = CU_MEM_LOCATION_TYPE_DEVICE;
            gp.location.id = dev;
            size_t gran = 0;
            if (cuMemGetAllocationGranularity(&gran, &gp, CU_MEM_ALLOC_GRANULARITY_MINIMUM) == CUDA_SUCCESS && gran)
                std::printf("VMM granularity     : %zu B (%.1f MiB) - the chunk an elastic K/V pool maps arrays in\n",
                            gran, gran / 1048576.0);
            else
                std::printf("VMM granularity     : the driver did not answer\n");
        } else {
            std::printf("VMM granularity     : cuInit failed\n");
        }
    }
    if (FILE* m = fopen("/proc/meminfo", "r")) {
        char line[256];
        unsigned long long total_kb = 0, avail_kb = 0;
        while (fgets(line, sizeof line, m)) {
            if (sscanf(line, "MemTotal: %llu kB", &total_kb) == 1) continue;
            if (sscanf(line, "MemAvailable: %llu kB", &avail_kb) == 1) break;
        }
        fclose(m);
        std::printf("/proc/meminfo       : MemTotal %.2f GiB, MemAvailable %.2f GiB\n",
                    total_kb / 1048576.0, avail_kb / 1048576.0);
    } else {
        std::printf("/proc/meminfo       : could not be read\n");
    }

    // ---- the mailbox: pinned host memory a kernel can see ----
    Mailbox* box = nullptr;
    Mailbox* box_dev = nullptr;
    if (cudaHostAlloc((void**) &box, sizeof(Mailbox), cudaHostAllocMapped | cudaHostAllocPortable) != cudaSuccess) {
        std::printf("FAIL: cudaHostAlloc(%zu B, mapped|portable) was refused: %s\n", sizeof(Mailbox),
                    cudaGetErrorString(cudaGetLastError()));
        return 1;
    }
    memset(box, 0, sizeof(Mailbox));
    if (cudaHostGetDevicePointer((void**) &box_dev, box, 0) != cudaSuccess) {
        std::printf("FAIL: cudaHostGetDevicePointer: %s\n", cudaGetErrorString(cudaGetLastError()));
        cudaFreeHost(box);
        return 1;
    }
    std::printf("mailbox             : %zu B pinned at %p, device pointer %p (%s)\n", sizeof(Mailbox), (void*) box,
                (void*) box_dev, box_dev == box ? "same address" : "different address");

    cudaStream_t stream = nullptr;
    if (cudaStreamCreateWithFlags(&stream, cudaStreamNonBlocking) != cudaSuccess) {
        std::printf("FAIL: no stream: %s\n", cudaGetErrorString(cudaGetLastError()));
        cudaFreeHost(box);
        return 1;
    }
    partner<<<1, kBody, 0, stream>>>(box_dev, rounds, device_spin, fence_kernel);

    unsigned int host_mismatch = 0, host_stale = 0, host_timeouts = 0, host_fences = 0;
    const long long t0 = (long long) time(nullptr);
    for (int round = 1; round <= rounds; ++round) {
        for (int i = 0; i < kPayload; ++i) box->host_payload[i] = expect_word((unsigned) round, (unsigned) i);
        if (host_barriers) { strata_store_fence(); ++host_fences; }
        __atomic_store_n(&box->host_flag, (unsigned) round, __ATOMIC_RELEASE);
        for (int w = 0; w < kBody; ++w) {
            unsigned int seen = 0;
            unsigned long long spins = 0;
            do {
                seen = __atomic_load_n(&box->dev_flag[w], __ATOMIC_ACQUIRE);
                if (++spins > host_spin) break;
            } while (seen < (unsigned) round);
            if (seen < (unsigned) round) { ++host_timeouts; continue; }
            if (host_barriers) strata_load_fence();
            for (int i = 0; i < kPayload; ++i) {
                const unsigned want = expect_word((unsigned) round, (unsigned) (w * kPayload + i));
                const unsigned got = box->dev_payload[w][i];
                if (got != want) {
                    if (box->dev_payload[w][i] == expect_word((unsigned) (round - 1), (unsigned) (w * kPayload + i)))
                        ++host_stale;             // last round's payload, under this round's flag
                    else
                        ++host_mismatch;
                    if (host_mismatch + host_stale <= 5)
                        std::printf("  OUT OF ORDER round %d worker %d word %d: the flag says round %d, the word is %u, "
                                    "it should be %u\n", round, w, i, (int) seen, got, want);
                }
            }
        }
    }
    const double secs = (double) ((long long) time(nullptr) - t0);
    cudaStreamSynchronize(stream);
    (void) cudaGetLastError();

    std::printf("--- results (%.1f s, %d rounds, %d workers) ---\n", secs, rounds, kBody);
    std::printf("host saw            : %d mismatched payload(s), %d stale word(s), %d flag(s) that never arrived\n",
                host_mismatch, host_stale, host_timeouts);
    std::printf("kernel saw          : %d mismatched host payload(s), %d timeout(s) waiting for a host flag\n",
                box->dev_host_mismatch, box->dev_host_timeouts);
    std::printf("fences run          : %u host store fence(s) (with the matching load fence), %u kernel "
                "__threadfence_system(s)\n", host_fences, box->kernel_fences);
    std::printf("variant             : host barriers %s, kernel fence %s\n", host_barriers ? "ON" : "OFF",
                fence_kernel ? "ON" : "OFF");
    cudaFreeHost(box);
    cudaStreamDestroy(stream);

    if (host_timeouts || box->dev_host_timeouts) { std::printf("RESULT: a doorbell never arrived\n"); return 1; }
    if (host_mismatch || host_stale || box->dev_host_mismatch) {
        std::printf("RESULT: variant %s ordered %d payload(s) wrong (the control variant expects that; the barriers "
                    "variant does not)\n", variant.c_str(), (int) (host_mismatch + host_stale + box->dev_host_mismatch));
        return 3;
    }
    std::printf("RESULT: variant %s ordered every round both ways on this board\n", variant.c_str());
    return 0;
}
