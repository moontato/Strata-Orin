# Orin expert residency: preliminary source audit

Status: **incomplete; not an implementation or a hardware qualification**. Baseline is
`59578a5c9` on `feature/upstream-orin`. The two-owner KV path is deferred.

## Findings so far

- `ExpertLayout` (`engine/include/strata/kernels/cpu/expert_layout.hpp`) describes the
  expert blobs used by the arena, cache, prompt path, CPU pool and GPU window. Native
  packs retain raw GGUF slices, with formats and sizes that can vary by layer. This
  is evidence of a common byte layout, not yet proof that every kernel, alignment,
  specialized pack, or graph path can consume a mapped alias safely.
- `ArenaExpertSource` loads the experts into its `PinnedArena`, obtains device aliases
  using `cudaHostGetDevicePointer`, and exposes per-expert aliases only for registered
  ranges (`engine/src/core/expert_source.cpp`, `ArenaExpertSource::open`, `pinned`,
  `device_alias`). Registration and alias acquisition can be partial or fail. The
  caller must check *each* required blob, not assume the entire arena is addressable.
  `ArenaExpertSource::close` deletes the arena; `PinnedArena::~PinnedArena` unregisters
  and releases its backing (`engine/src/core/pinned.cu`). Consumers, including
  captured graphs, must finish before that teardown.
- `ExpertCache::open` (`engine/src/core/expert_cache.cpp`) allocates and zeroes a
  separate device allocation (or a mapped VMM allocation), and tracks slot residency.
  On a unified-memory system this is still a distinct physical allocation; a device
  alias of the host allocation is not another expert copy. Actual allocation sizes
  can include padding and other storage, so neither number should be inferred from a
  count alone.
- Existing partial-residency decode can use mapped aliases: the host planner in
  `expert_source.cpp` publishes `device_alias` pointers for its selected miss groups;
  `Verifier` in `engine/src/core/verify.cpp` sends those pointers to the grouped GPU
  expert operation. `--pcie-mode direct` selects this direct path, while the automatic
  mode selects a copy kernel into staging (`generate.cpp`, near `set_pcie_mode`).
  The planner's miss share, staging capacity, pinned checks, CPU fallback and other
  dispatch restrictions still apply. This existing option is **not** a demonstrated
  all-expert shared-backing mode, and mapped addressability is not cache residency.
- At least one native prefill streamed path (`engine/src/prefill/prefill.cpp`,
  `stage_one` near line 7860) copies registered host blobs to `stage_dev` using
  `cudaMemcpyAsync`; simply switching decode to direct mode does not remove prompt
  transfers. Other prompt implementations and their lifetime and alignment contracts
  still need auditing.
- Upstream `--resident-experts` enables mmap-backed resident CPU experts and related
  options (`generate.cpp`, option parsing and resident RAM setup). Its complement
  ownership and pinning are different from the full `ArenaExpertSource`; the flag
  must not be treated as a request for direct GPU access to every expert.
- `generate.cpp` has a conditional zero-slot path for a native pack with a profile,
  CPU pool and owned prompt buffers. It describes CPU plus PCIe-share execution; it
  is not an all-expert GPU residency guarantee.

## Remaining work before implementation

Trace all relevant source variants, actual CUDA kernels and format-specific alignment,
all prefill dispatches, graph capture and mutable residency tables, zero-slot setup,
request/stream scheduling, accounting and teardown. Establish an integrated-CUDA-only
capability gate and fail closed for unsupported modes. In particular, verify aliases
for every expert and graph lifetime, and do not use cache residency metadata as if a
mapped host alias occupied a device-cache slot. Design and test transfer and execution
counters without changing the reference path.

A native Orin build and measured correctness, residency, memory, transfers and
performance remain required. The reported 19.92 GiB figures and throughput are
operator-provided observations, not measurements made by this audit. No performance
or physical-memory saving is claimed from these source observations.
