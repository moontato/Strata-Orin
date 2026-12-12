# One pool of RAM: an AGX Orin (SM87, ARM64, CUDA 13.2) reading of two engine behaviours

A Jetson Orin has one memory. The GPU's "VRAM" and the system's RAM are the same bytes, so a figure that is
correct for a discrete card - "20 GiB free on the GPU" - says nothing on its own about what the board can still
give this process. This page describes two changes made on `feature/upstream-orin`, pinned at upstream
`7db50583baa0cb355bcb156cd51651260c771546` (tree `48adcb9b3df1beb459c23b6779a2b9e830115020`), and what each of
them was measured with. Nothing on this page was measured on an Orin: the code was written and tested on a Linux
x86-64 host, and the Orin numbers quoted here come from the operator's report of 2026-12-12.

## The board it is written for

AGX Orin, 61 GiB RAM, aarch64, CUDA 13.2.86, GCC 13.3.0, running Qwen4-35B-A3B UD-Q4_K_XL (native trunk GGUF plus
the expert pack, PLE from the original shard 2, `--kv int8`, `--prefill 1024`, `--max-context 262144`, `--spec 2`,
`--batch 2`, `--conversation-cache-mib 0`, `--vram-reserve-mib 8192`, automatic expert cache). Reported for that
running server: process RSS 53.4 GiB, 41.2 GiB held through NvMap, about 5.4 GiB of `MemAvailable` left. The
device-side "free" figure was not reported from that board, and no figure of that kind is quoted below.

What those numbers mean for arithmetic: 41.2 GiB mapped through NvMap is RAM the graphics driver holds *and* RAM
the OS cannot use for anything else. A plan priced against a device-side free figure and a plan priced against
host RAM are therefore pricing the same bytes.

## 1. `STRATA_UMA_CAP_FREE=1`: size the auto expert cache from the RAM that is left

`src/core/expert_cache.cpp`'s `device_free_bytes()` detects an integrated device on Linux (`cudaDevAttrIntegrated`)
and **raises** CUDA's free figure to `MemAvailable - headroom` when the OS reports more than the driver. It never
lowers it. `src/program/generate.cpp` sizes the automatic expert cache, the prompt path's reservation and the PLE
residency from that figure. The cap is the missing half, in the same place the HIP path already does it
(the `#if defined(STRATA_USE_HIP) && !defined(_WIN32)` block): on a CUDA integrated device, with the variable set,
the figure the cache is sized from is

```
min(what the driver reports free, max(cgroup-bounded MemAvailable - reserve, 0))
```

with `reserve` the same `strata::core::uma_desktop_reserve_bytes()` the HIP block uses (the larger of 8 GiB and 8%
of the installed RAM; `STRATA_UMA_RESERVE_GIB=<GiB>` sets it, `0` keeps the uncapped figure). The engine prints
the three figures it used:

```
strata generate: expert cache auto: STRATA_UMA_CAP_FREE: this GPU shares the system's memory: 20.00 GiB free on the
GPU, but the OS has 5.40 GiB available and 8.00 GiB stay for the system, so the cache is sized from 0.00 GiB
(STRATA_UMA_RESERVE_GIB changes the reserve, 0 keeps the uncapped figure, --expert-cache N sets the cache)
```

(The 20.00 GiB and 12.00 GiB in the tests are stand-ins for a device-side figure, not measurements: the point of
those cases is the rule.)

**What it does not do.** It is opt-in: unset or `0`, the sizing is what the last release did. It is compiled only
for Linux non-HIP builds. It caps only the automatic size - an explicit `--expert-cache N` is kept as asked. It
does not refuse a start, it does not touch `--vram-reserve-mib`, and it is not inside `device_free_bytes()` (that function has twenty-one call sites in four
files, and changing it would change all of them at once). The HIP block, the WDDM
block and every discrete-card path are untouched.

**How it was checked (host, no GPU, no CUDA toolkit).** `tools/check_uma_cap_block_compile.py` slices the block out
of `generate.cpp` at its own markers and compiles it against the declarations it makes of the runtime, then runs
seven cases: variable unset and `=0` (figure unchanged); `=1` with 5.4 GiB available and the default reserve
(sized from 0, the line printed); `=1` with 12 GiB available (sized from 4 GiB); `=1` with
`STRATA_UMA_RESERVE_GIB=0` (unchanged); `=1` on a discrete card (unchanged); `=1` when the host-memory read fails
(unchanged, the CUDA error cleared). `tools/check_uma_cap_wiring.py` holds the wiring to the same promises from
the source, and `tools/check_uma_cap_wiring_negative.py` mutates a copy six ways (cap on by default; lowered
without the binds test; the cap moved into `device_free_bytes`; the integrated attribute replaced; the reserve-0
escape removed; the overflow guard of the slot estimate removed) and requires each one named. All three run under
`ctest` as `uma_cap_wiring_guard`, `uma_cap_wiring_negative`, `uma_cap_block_compile`.

## 2. What two long contexts cost, written down

`include/strata/core/uma_cache.hpp` now holds the arithmetic as `uma_slot_budget(budget, bytes_per_token,
max_context, sessions)`: bytes per session, the total, how many sessions the pool holds, and a saturating guard so
an estimate that would wrap 64 bits is reported as a wrap ("refusing to plan against it") rather than as a small
number. Its line says which figures it used.

For the running configuration's INT8 KV the per-token cost is `src/core/layer.cpp`'s own layout - K and V one byte
an element plus one fp16 scale per `KV_Q8_GROUP = 64` elements, in the attention layers only. On `q4_lite`
(`include/strata/core/geometries/q4_lite.hpp`: 40 layers, `qsa_interval` 4, `n_head_kv` 2, `head_dim` 256) that is
10 layers x 2 heads x (256 + 256 + 8 + 8) = **10,560 B a token**, **2.58 GiB** for one 262,144-token session and
**5.16 GiB** for two of them. The indexer's pooled keys and the GDN recurrent state are not in that number; they
are the caller's to add.

Against the 5.4 GiB that board reports as available, two such sessions fit with a few hundred MiB to spare and
nothing else does: an expert-cache complement, a conversation cache, a draft (MTP) allocation or a picture each
take bytes from the same pool. **`uma_slot_budget` is not yet called from a start path** - it is the arithmetic a
follow-up can price a `--batch 2` start with, tested as part of `uma_cache_test` (which now covers the 10,560
B/token case, three sessions fitting 8 GiB and four not, and the wrap cases).

## 3. Host-to-GPU doorbells on ARM

`include/strata/hy4flash_gguf/own.hpp` is the acquire/release pair the GGUF engine's mapped-host doorbells use
(`device_loop.inc`, `forward.cu`'s `flag_load`/`flag_store`, `window_supply.inc`'s `plan_ready`, `cpu_ready` and
`ready[]` epochs); the kernels on the other side publish with `__threadfence_system()`. Compiled for aarch64,
`__atomic_load_n` and `__atomic_store_n` are `ldar` and `stlr` - the **inner** shareable domain. `include/strata/
platform/cpu_relax.hpp` (upstream's port of PR #1077) already spells out what a coherent device needs on ARM - a
`dmb oshst` before a host store a device will read, a `dmb ishld` after a spin saw a flag the device raised - and
`src/core/session.cpp`, `src/core/verify.cpp` and `src/core/mtp.cpp` use them for the other engine's doorbells.
This engine's doorbells did not. They do now, on aarch64 only.

**What it does not do.** Nothing on x86: the instruction streams of both templates, compiled from the committed
tree and from the tree as it is at `-O0` and `-O2` for `-std=c++17` and `c++20`, are identical (78 / 13 / 81 / 13
instruction lines, GCC 13). The MSVC branch is unchanged; no barrier instruction is written in this header; no call
site, kernel or graph changed; the barriers sit in host code only (a destructor, a host loop, host static
helpers), so no ARM asm enters device code. Checked by `tools/check_hy4_doorbell_order.py`, whose own teeth are
checked by `tools/check_hy4_doorbell_order_negative.py` (five mutations: load barrier dropped; store barrier moved
into the x86 branch - the instruction streams then differ; a barrier written by hand; the x86 branch rewritten; the
store barrier weakened from `oshst` to `ishst`). Registered as `hy4_doorbell_order_guard` and
`hy4_doorbell_order_negative`.

**What a barrier does not prove.** It orders the host's own accesses. Whether the Tegra driver makes a kernel's
write to a host-mapped page visible to a CPU load, and in which order, is a hardware question: it needs a
handshake/stress run on the board (write a payload, publish the flag, read it from the other side, thousands of
rounds, with and without the barriers) before this is called qualified. That run has not been done.

## What was not measured, stated plainly

- Nothing here was compiled for aarch64: this host has no aarch64 cross compiler and no clang, so the `ldar` /
  `stlr` / `dmb` sequences the Orin will get were read in the source, not emitted. The Orin build itself is the
  check for that.
- `generate.cpp` was not compiled here at all (no CUDA toolkit): its cap block was compiled as a slice, against
  stub declarations, which is not the same as the CUDA build.
- `engine/CMakeLists.txt` was not configured here (no cmake on this host); its edit was checked for balanced
  nesting and quoting only.
- No model was loaded, no token was generated, no memory was measured, no throughput was compared, and no running
  service was touched. The cap's effect on speed on an Orin is unmeasured.

## What this branch has not done yet

`--kv-resident` / `--kv-grow` and the elastic VMM ranges (`src/q4lite/q4_kv_elastic.cu`, `src/core/vmm.cpp`) are
upstream's and stay upstream's: no engine-owned KV pool, no physical preallocation of a whole 262,144-token
context, and no change to how sessions are placed, has been ported. Hybrid-state and image-aware checkpoints, MTP
drafter changes, sampling and context-fitting changes, and the OpenAI-facing serve layer have not been touched
either. Upstream already has its own MTP (`src/core/mtp.cpp`), its own prompt/checkpoint machinery and its own
serve layer, and the rule on this branch is to measure against those before replacing any of them.
