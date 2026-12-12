// src/core/mem_admission.cpp - reading the memory figures an admission decision is made from.
//
// The decision itself is in include/strata/core/mem_admission.hpp (pure arithmetic, host-testable).  This file is
// the part that talks to the runtime and the OS, and it deliberately reads the RAW driver figure:
// `device_free_bytes()` (src/core/expert_cache.cpp) already raises CUDA's free figure to MemAvailable minus its own
// headroom on an integrated device, and a decision made from that figure and MemAvailable together would subtract
// the system's share twice.  An admission point prices the raw figure and the host figure against one reserve.
#include "strata/core/mem_admission.hpp"

#include "strata/core/expert_source.hpp"   // detail::host_available_memory: MemAvailable, cgroup-bounded
#include "strata/platform/memory.hpp"      // total_physical_memory

#include <cuda_runtime.h>

#include <cstdio>

namespace strata::core::admission {

Facts read_facts(int device_ordinal) {
    Facts f;
    f.reserve = reserve_bytes(strata::platform::total_physical_memory(), std::getenv("STRATA_MEM_RESERVE_GIB"));

    size_t free_b = 0, total_b = 0;
    if (cudaMemGetInfo(&free_b, &total_b) == cudaSuccess && total_b > 0) {
        f.device_known = true;
        f.device_free = free_b > total_b ? total_b : free_b;   // a driver that reports free > total is not a bigger card
        f.device_total = total_b;
    } else {
        (void) cudaGetLastError();   // not this decision's error to report later (the note in expert_cache.cpp)
    }

    // Is the device's memory the system RAM?  STRATA_MEM_UNIFIED=1|0 says so outright (a board the runtime does not
    // answer for, or a person who wants the decision made the other way); otherwise the device is asked.  The SYCL shim
    // has no integrated attribute (include/strata/sycl_compat/cuda_runtime.h) and the gfx906 HIP compat layer has none
    // either: there the answer is not assumed, it is recorded as unknown, and strict admission refuses rather than
    // pricing a shared board as a discrete one (see evaluate in include/strata/core/mem_admission.hpp).
    const char* force = std::getenv("STRATA_MEM_UNIFIED");
    if (force != nullptr && (force[0] == '0' || force[0] == '1')) {
        f.integrated_seen = force[0] == '1' ? 1 : 0;
        f.unified = f.integrated_seen == 1;
        f.source_unified = f.integrated_seen == 1 ? "one pool (STRATA_MEM_UNIFIED=1)" : "two pools (STRATA_MEM_UNIFIED=0)";
    }
#if defined(__linux__) && !defined(STRATA_USE_SYCL) && !defined(STRATA_HIP_GFX906)
    else {
        int integrated = 0;
        if (cudaDeviceGetAttribute(&integrated, cudaDevAttrIntegrated, device_ordinal) == cudaSuccess) {
            f.integrated_seen = integrated != 0 ? 1 : 0;
            f.unified = f.integrated_seen == 1;
        } else {
            (void) cudaGetLastError();   // not this decision's error to report later
            f.integrated_seen = -1;
            f.source_unified = "integrated status unknown (cudaDeviceGetAttribute did not answer): priced as two pools";
        }
    }
#else
    else {
        f.integrated_seen = -1;
        f.source_unified = "integrated status unknown (this build has no integrated attribute): priced as two pools";
    }
#endif

    strata::core::detail::HostMemory hm;
    if (strata::core::detail::host_available_memory(hm)) {
        f.host_known = true;
        f.ram_available = hm.available;
        f.cgroup_limit = hm.cgroup_limit;
    }
    f.ram_total = strata::platform::total_physical_memory();

    std::string src;
    src += f.device_known ? "cudaMemGetInfo (raw)" : "cudaMemGetInfo: none";
    src += f.host_known ? " + /proc/meminfo (cgroup-bounded)" : " + host RAM: none";
    src += !f.source_unified.empty() ? " [" + f.source_unified + "]"
         : f.integrated_seen == 1 ? " [integrated device: one pool]"
         : f.integrated_seen == 0 ? " [discrete device: two pools]" : " [integrated status unknown]";
    f.source = src;

    // What the decision needs.  On an integrated board both figures are required: the aperture and the RAM are the
    // same pool, and pricing one of them alone is the double-counting this file exists to avoid.
    // CUDA answers per process.  STRATA_VRAM_FREE=device (the NVML builds of expert_cache.cpp) reads the whole card
    // for the expert cache; this decision uses CUDA's figure, which on a shared card is the smaller, safer one.
    if (!f.device_known) {
        f.why = f.integrated_seen == 1 ? "cudaMemGetInfo did not answer (the aperture is unknown and the pool is shared)"
                                       : "cudaMemGetInfo did not answer (the card's free memory is unknown)";
        return f;
    }
    if (f.unified && !f.host_known) {
        f.why = "MemAvailable (cgroup-bounded) did not answer: on a shared pool the host figure is the only one that "
                "counts what other processes hold";
        return f;
    }
    if (f.ram_total == 0) {
        f.why = "installed RAM could not be read, so the reserve could not be derived";
        return f;
    }
    f.ok = true;
    return f;
}

}  // namespace strata::core::admission
