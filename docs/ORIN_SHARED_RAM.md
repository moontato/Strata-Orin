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

**Scope and unread readings.** It is opt-in: unset or `0`, the sizing is what the last release did. The uncapped first
sizing reuses its existing `free_b` and full reserve without adding a device-memory read; later sizings keep the reads
they already made. It is compiled only for Linux non-HIP builds and caps only the automatic size - an explicit
`--expert-cache N` is kept as asked. It does not change the operator's `--vram-reserve-mib`; it changes only how much of
that figure a sizing may keep *again*, section 1b below. It is not inside `device_free_bytes()` (that function has
twenty-one call sites in four files, and changing it would change all of them at once). The HIP block and WDDM block
are untouched.

When the cap is armed, each cache sizing pairs its device-free figure with the reserve adjustment from the same
shared-RAM observation. If a later observation fails, advisory mode uses that read's raw device-free figure and the full
reserve - it does not keep credit for a floor an earlier reading took. Strict admission refuses that sizing because it
cannot confirm the floor it was asked to use. If the initial requested cap cannot be read, strict refuses before sizing;
advisory continues with the uncapped device figure. A device that reports itself discrete has no shared floor and uses
the unchanged path.

**How it was checked (host, no GPU, no CUDA toolkit).** `tools/check_uma_cap_block_compile.py` slices the block and
its state out of `generate.cpp`, compiles against declared runtime stand-ins and the real arithmetic header, and runs
ten cases. It checks that unset and `=0` add no device read, that an armed cap re-reads the pair once, the capped
figures for 5.4 GiB and 12 GiB available, reserve `0`, a discrete device, an unreadable initial host figure in advisory
and strict modes, a cap that binds nothing, and a device that reports itself non-integrated. The cap wiring guard
checks the source contract, and `tools/check_uma_cap_wiring_negative.py` catches 15 mutations, including the extra
uncapped read, stale floor credit, stale free figure, strict refusal and the cap leaking into
`device_free_bytes()`. All three run under `ctest` as `uma_cap_wiring_guard`, `uma_cap_wiring_negative`, and
`uma_cap_block_compile`.

### 1b. The floor it shares with `--vram-reserve-mib`: kept once, not twice

The cap above and `--vram-reserve-mib` are one claim on one pool. `--vram-reserve-mib` is "leave this much free once
everything is loaded"; on a board whose graphics memory is system RAM, that is the same bytes the cap holds for the
system. Sizing from the capped figure and then deducting the whole reserve keeps the floor out twice, and on the board
it took the cache to nothing:

| run (AGX Orin, 61 GiB, CUDA 13.2.86, aarch64, 2026-12-13) | what the engine reported |
|---|---|
| uncapped baseline | 14.17 GiB read free, 8,192 MiB reserve, 256 MiB late allowance -> **3,045 resident expert slots**, 75.8% GPU routing / 12.9% CPU, **33.0 tok/s** aggregate, 7.19 GiB `MemAvailable` after startup |
| `STRATA_UMA_CAP_FREE=1`, before this fix | 14.81 GiB raw CUDA free, 14.83 GiB `MemAvailable`, the cap's 8 GiB -> 6.83 GiB, then 8,192 MiB deducted from that -> **0 resident experts**, 48.3% CPU routing, **25.2 tok/s**, 13.21 GiB `MemAvailable` after startup |

The reserve is one claim, not a sum (`shared_floor_once`, `include/strata/core/uma_cache.hpp`): the cap applies the
UMA reserve to `MemAvailable`, and sizing keeps only the part of `--vram-reserve-mib` that exceeds that actual reserve.
The CUDA-to-capped-free difference is not used as reserve credit: it can also include RAM already consumed or an
aperture/host-availability mismatch. In the figures above, all 8,192 MiB of the sizing reserve overlaps the confirmed
8 GiB UMA floor, so no additional reserve is deducted from the 6.83 GiB cache budget.

This distinction matters when the CUDA free figure is much larger than host availability. For example, 20 GiB CUDA
free, 10 GiB `MemAvailable`, an 8 GiB UMA reserve, and a 12 GiB `--vram-reserve-mib` produce 2 GiB after the UMA
floor, but still leave 4 GiB of the VRAM reserve to subtract: zero bytes for the expert cache. This is an arithmetic
regression case, not a new Orin measurement.

That is everything the engine really allocates after the cache and is still deducted in full at every sizing: the
prompt path's own buffers (`prefill_mib`), the drafter's bind (`mtp_bind`), `--pipeline-windows` (`pipe_first`) and
the late allocations `include/strata/core/auto_cache.hpp` prices (`kLateAllocMib`, 256 MiB). A headroom already held
is not a second headroom; an allocation that will happen is not a headroom at all.

**Where it is applied, and where it deliberately is not.** Eight cache sizing points call `cache_budget()`. With the
cap armed, one observation supplies both the free figure and the reserve kept out of it, and every re-read after an
allocation gets a fresh pair. The first sizing uses the pair from its own read, not the cap block's older figure. A
failed advisory re-read pairs raw free bytes with the full reserve; strict mode refuses it. With the cap off, the first
sizing still uses the original `free_b` and full reserve with no added device read. The post-cache shrink loop remains
upstream's: it compares what the device *actually* has left after allocation with the reserve asked to be left. The
Linux HIP integrated block (the Strix Halo path) also keeps its own sizing, measured by upstream and not covered here.
Neither changes without its own measurement.

**How it was checked (host, no GPU, no CUDA toolkit).** `tools/check_uma_reserve_single_count.py` slices the shared-floor
declarations, the cap block and the sizing's reserve line out of `generate.cpp` at their own markers, compiles them
against the runtime's own declarations, and runs them against the figures in the table: the capped budget must be
`MemAvailable - 8 GiB`, the sizing's own keep-free figure must be exactly the part above the actual UMA floor, the slot count
derived from the board's baseline (3,045 slots from 14.17 GiB - 8,192 MiB - 256 MiB) must be *matched or beaten* with
the cap on (it comes out at 3,374), the same sizing with the reserve deducted in full must reproduce the board's zero
(a check on the harness, so the guard is measuring the reported failure and not its own arithmetic), a re-read must be
capped, unequal reserves must protect `max` and nothing else, and every case with the cap off - unset, `=0`, a discrete
card, an unread `MemAvailable`, a board where the GPU's own figure is already the smaller - must be the old sizing.
`tools/check_uma_reserve_single_count_negative.py` mutates a copy twenty-two ways, including the `max` rule and MiB
rounding, a reserve charged twice, a failed observation retaining earlier floor credit, the first sizing keeping the
cap block's stale figure after its own read fails, strict mode pricing an unread figure, a re-read escaping the cap,
and the one-observation rule leaking into the HIP-only block. Each mutation must be named. A guard that skips when the code it checks is gone is
reported as a failure, not as a skip.

## 2. What two long contexts cost, written down

`include/strata/core/uma_cache.hpp` now holds the arithmetic as `uma_slot_budget(budget, bytes_per_token,
max_context, sessions)`: bytes per session, the total, how many sessions the pool holds, and a saturating guard so
an estimate that would wrap 64 bits is reported as a wrap ("refusing to plan against it") rather than as a small
number. Its line says which figures it used.

For the running configuration's INT8 KV the per-token cost is `src/core/layer.cpp`'s own layout - K and V one byte
an element plus one fp16 scale per `KV_Q8_GROUP = 64` elements, in the attention layers only. On `q4_lite`
(`include/strata/core/geometries/q4_lite.hpp`: 40 layers, `qsa_interval` 4, `n_head_kv` 2, `head_dim` 256) that is
10 layers x 2 heads x (256 + 256 + 8 + 8) = **10,560 B a token**, **2.578125 GiB** (2,768,238,336 B) for one
262,144-token session and **5.15625 GiB** (5,536,476,672 B) for two of them. The engine's own line prints these
rounded to 2.58 GiB and 5.16 GiB; the exact figures are what a budget is compared against. The indexer's pooled keys
and the GDN recurrent state are not in that number; they are the caller's to add.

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

## 4. Whether a start fits: `STRATA_MEM_ADMIT` (opt-in, unset by default)

**What was missing.** `generate.cpp` had one host-side check before it carved batch slots (`STRATA_SLOT_RAM_RESERVE_GIB`):
it counted a slot's pinned host K/V against `MemAvailable` and recommended fewer slots. Nothing priced the other half
of a start - the device arenas, the elastic K/V's growth, the experts' arena, the drafter - and nothing said that on a
board whose graphics memory *is* its RAM those two figures are the same memory. A start could be approved twice: once
against "free VRAM", once against "available RAM", for bytes that come out of one pool.

**The four units, kept apart** (`include/strata/core/kv_backing.hpp`, `include/strata/core/mem_admission.hpp`):

| | what it is | how it is charged |
|---|---|---|
| logical capacity | the cells `--max-context` allows | never charged; it prices what growth will need |
| virtual reservation | the address space `VmmRange::reserve` took (`qsa_state_init`'s `at`) | reported, never charged |
| committed backing | mapped VMM chunks, `cudaMalloc`'d arenas, pinned host pages | charged |
| the two copies | a streamed session's VRAM window *and* its pinned host copy | on an integrated board their **sum** against one pool |

The sizing is shared, not re-derived: `src/core/layer.cpp` now builds its elastic pools' per-array sizes with
`kv_elastic_arrays`, the same function a start is priced with, and the ledger prices with the functions that do the
allocating - `session_bytes` is the arena the `cudaMalloc` a few lines later asks for, `qsa_kv_host_bytes` is what one
conversation's pinned copies took, `qsa_state_bytes` is the drafter's state, `kv_block_bytes` stays the host copy's
width. `kv_backing_test` pins the numbers: for the shapes this build compiles (`n_head_kv` 2, `head_dim` 256,
`page_size` 4) a K/V block is 4,224 B in INT8 (1,056 B a cell — the width `kv_stream.hpp` quotes), 2,304 B in Q4_0,
3,264 B in K8V4 and 8,192 B in F16; one elastic pool of a 262,144-cell INT8 layer reserves 264 MiB and maps 20 MiB at
`--kv-grow`'s first 16,384 cells; ten such layers (the q4_lite geometry) are 2,640 MiB = **2.578125 GiB** at the whole
context (264 MiB x 10 = 2,640 MiB, and 2,640 MiB is 2.578125 GiB - the divisor is 1,024, not 1,000), and two
conversations at that size are
5,280 MiB = **5.15625 GiB** before any additional state or padding.

**One reserve, one reading.** The decision reads the raw `cudaMemGetInfo` figure and `MemAvailable` (cgroup-bounded,
`src/core/expert_source.cpp`), and takes the reserve once, from `uma_desktop_reserve_bytes` - the same function and
the same variable (`STRATA_UMA_RESERVE_GIB`) the expert-cache cap uses; `STRATA_MEM_RESERVE_GIB=<GiB>` overrides it for
the decision alone, `0` prices against everything available. It deliberately does **not** use `device_free_bytes()`:
that already raises CUDA's figure to `MemAvailable - STRATA_UMA_HEADROOM_GIB` (default 6), and pricing against that
*and* against `MemAvailable` would take the system's share out twice. The audit of the cap against that raising is
this: with `STRATA_UMA_CAP_FREE=1` the auto cache figure becomes
`min(raw_cuda_free, MemAvailable - headroom, MemAvailable - reserve) = min(raw_cuda_free, MemAvailable - max(headroom, reserve))`
— one reserve, the larger of the two, not their sum. That is what the two blocks compose to; it was worked out from
the two functions' text, not measured on a board.

**Two asks, not one.** The ledger is asked twice: once before any session arena is `cudaMalloc`'d (the solo session and
each stage's, their pinned copies, their elastic pools, the experts' arena, the drafter), and once before the batch
slots are carved (the slots' arenas and pinned copies, the slots' elastic pools, against the budget the first ask's
allocations left). It is not one ledger inside the batch path: `--kv-grow`'s elastic pools exist only when
`o.batch == 0` (`generate.cpp`'s own gate), so a ledger that ran only in the batch path could never reach its elastic
lines - the branch that prices the K/V growth was unreachable in the configuration that has the pools. Each ask names
the point it prices, in its first line.

**Strict or advisory.** `STRATA_MEM_ADMIT=advisory` prints the ledger and starts. `=strict` refuses, before anything
that ask prices is allocated, when the committed demand does not fit - and also when a figure it would have priced
against could not be read: `cudaMemGetInfo` silent on a shared pool, or no `MemAvailable`, is a refusal, not a pass.
Strict mode never lets the engine run a different start than the one that was asked for, at the four places the engine
degrades what was asked: `--batch` turned off by the capability gate, `--batch` cut to what a batch window holds,
the recommendation's cut (`may_cut = reserve_asked && adm != Strict`), a slot whose session does not fit (upstream
runs with fewer slots), and fewer than two slots fitting (upstream turns `--batch` off). Strict asks
`strict_keeps_what_was_asked` at each and exits 1 instead. A misspelled value runs nothing and says so. Unset: none of
this runs and the start is the last release's.

**When nobody answers the pool question.** `cudaDevAttrIntegrated` is asked, and three answers are possible: shared,
separate, and no answer (the SYCL shim has no such attribute, nor does the gfx906 HIP compat layer; a driver can also
simply fail it). An unanswered question is not treated as "separate pools" in silence: the ledger prints its
two-pool arithmetic and says the question went unanswered, and `=strict` refuses it. `STRATA_MEM_UNIFIED=1|0` answers
it outright and is what a build without the attribute must be given to run strict admission at all.

**What was checked.** `kv_backing_test` and `mem_admission_test` (pure arithmetic, `-std=c++17` and `c++20`,
`-Wall -Wextra -Wpedantic`, GCC 13): the widths above, parity with the engine's own `kv_q8_bytes_per_cell` /
`kv_q4_bytes_per_cell` for four formats and 64 shapes, the reserve-and-map arithmetic with growth from 16,384 cells to
262,144, the wrapping guards, a shared pool charging a device line and a host line as one sum, a budget that is
`min(aperture, available - reserve)` and *not* `available - reserve - reserve`, a missing figure refusing, a discrete
card's two budgets, an unanswered integrated question refusing in strict mode and named in either mode, saturation
instead of wrap, and the ledger text naming the figures and the point it prices.
`mem_admission_block_compile` slices the production admission code out of `generate.cpp` - the ledger builder, the
`--batch` normalization, the carve loop, the "not two slots fit" branch - compiles it against stub declarations and
runs 14 cases, each in a configuration the engine accepts: unset; advisory over budget; strict refusing at the first
ask (with the second ask never reached); strict with `--batch 0` and elastic pools (where the elastic lines do print);
strict and advisory against a `--batch` a window would cut; strict and advisory against a slot whose `cudaMalloc`
answers no; strict and advisory with one slot left; strict and advisory with the integrated question unanswered;
strict with `cudaMemGetInfo` silent; and a misspelled value. Which is how `strata::kernels::qsa_shapes` in the block
became `strata::core::qsa_shapes` instead of an Orin build error. `tools/check_kv_backing_parity.py` holds the wiring
to those promises - including the order (machinery, ask, allocation, ask, allocation) - and
`tools/check_kv_backing_parity_negative.py` catches 15 mutations of it (the layout back to its own inline arithmetic;
a width changed; mapped chunks reporting the reservation; the overflow guard removed; pricing against
`device_free_bytes()`; the reserve taken from the device figure as well; a missing `MemAvailable` treated as a pass;
strict mode cutting `--batch`; the refusal removed; the second ask dropped; a slot that stops refusing; elastic lines
printed with no elastic pools; an unanswered integrated question answering itself; the arena figure computed twice; the
first ask moved after the arena it was meant to protect). `tools/check_cuda_source_syntax.py` compiles the engine's
host sources - `generate.cpp` among them - with `-fsyntax-only` against stand-in CUDA declarations, in the flash_next
and q4_lite configurations (12 compilations), and its own teeth are checked by
`tools/check_cuda_source_syntax_negative.py` (6 mutations, each reported): this is the screen that would have caught
the unescaped quotes in the `STRATA_MEM_ADMIT` diagnostic and the missing declaration of `read_facts`, both of which
survived every pure test. `tools/check_guard_tools_parse.py` parses all 10 guard scripts, because a guard script that
does not parse is a guard that is not running - one of this branch's own scripts was exactly that. All of them are
registered under `STRATA_BUILD_TESTS`, and the two test executables need no CUDA, so they build and run on the Orin
itself.

**What the ledger does not price, listed by where it happens.** A ledger that prices some of a start and is silent
about the rest is read as covering the start. It does not, and this is the audit of what is left out, with the line
that does the allocating. The ledger's own note prints these names at every ask, so they are in the engine's output
and not only in this document. The `file:line` references are where each allocation was when this audit was written
(2026-12-13); lines move as a file is edited, so each row also names the call, and what is checked by a guard is the
name in the note the engine prints.

| what | where it takes memory | is it priced |
|---|---|---|
| the model's weights, the n-gram table when `--ple-lock` pins it | before the first ask | not a line, and it does not need to be: they are inside the `cudaMemGetInfo` and `MemAvailable` figures the decision reads, so the ask neither protects nor re-charges them |
| the experts' **host** bytes (every expert's blob, summed) | depends on this start's residency policy: `--resident-cpu-experts` / `--resident-soft` build an arena (clamped by `--resident-budget-gib`) and pin them, a start without them reads the same bytes through the file cache and never holds them all at once | **charged as one host line at every ask, as a whole-expert upper bound** - and said as one. Nothing here measures what is resident in RAM at the instant of the ask, so the ask cannot know whether these bytes are already inside the read figures or still to come; where the policy pinned them earlier, the line charges them a second time, and the note prints the ask's total with and without the line rather than picking a reading |
| the conversations' session arenas | `generate.cpp` `cudaMalloc(session_bytes(...))`, right after each ask | priced, by the same `session_bytes` the `cudaMalloc` asks for |
| a conversation's pinned K/V copies | `qsa_kv_host_bytes()`, read after a session was initialised | priced (from `kv_backing.hpp` when nothing is pinned yet, and the line says it is an estimate) |
| the elastic K/V: reservation, what is mapped now, growth to `--max_context` | `src/core/layer.cpp` through `kv_elastic_arrays` | priced, in three lines, growth marked as growth |
| the experts' **VRAM** cache slots | `src/core/expert_cache.cpp:662` (`cudaMalloc` of the arena); the auto figure is sized later, in the `if (o.expert_cache < 0)` sizing branch of `generate.cpp` | **not priced** - the ask runs before the cache is sized, and `STRATA_UMA_CAP_FREE` is what limits it afterwards |
| the drafter's weights and buffers | `src/core/mtp.cpp:350, 468, 606, 652, 687, 830` | **not priced** (its K/V state is a line, as an upper bound) |
| the prompt path's chunk buffers | `src/prefill/prefill.cpp:1177, 1904, 2599` | **not priced** |
| the prompt-lookup scratch, the logits row, the embedding and next-token buffers | `generate.cpp:11583-11591, 9316, 11790, 11799` | **not priced** |
| a pinned host layer stage under `--resident-cpu-experts` | `generate.cpp` (`cudaHostAlloc`) | priced as part of the experts' host bytes line, which is an upper bound |
| a conversation cache that sizes itself (no `--conversation-cache-mib`), and prompt checkpoints beyond that budget | sized later | the budget is priced when given; the self-sized case and checkpoints beyond it are **not priced** |
| the serve process (Python), and the tokenizer | `serve/` | not priced, and not this ledger's business |

So: `strict` prices the sessions, the pinned copies, the elastic pools, the drafter's K/V state and - as an upper
bound, not a measurement - the experts' host bytes, and says out loud that the experts' VRAM cache, the drafter's own
weights, the prompt path's buffers and the checkpoints are outside it. `STRATA_UMA_CAP_FREE` is the knob for the first
of those, and it is a separate opt-in.

The same three names must not be read as the same bytes: the experts' **VRAM** cache (`expert_cache.cpp:662`, a
`cudaMalloc`, not priced by any ask), the experts' **host** bytes (a host line every ask does charge, as an upper
bound), and what the residency policy already pinned (inside the read figures, charged by nothing). An earlier version
of this document and of the ledger's note listed the host arena as both already held and unpriced, and the ask charged
it as a line at the same time - the same bytes promised as spent and not spent. The note now says which of the three
it is pricing, and prints the total both ways where it cannot tell.

**Growth is a separate question from startup.** The growth line prices a context reaching `--max_context` from the
cells mapped at init; it says nothing about what a long conversation does to the experts' arena or to the conversation
cache, and no ask of this ledger is a promise about an allocation made after the start is serving. The n-gram table
under `--ple-lock`, checkpoint and cache files (disk, not RAM) and the server process are named in the ledger as not
priced. The operator's 5.4 GiB `MemAvailable` on the Orin was measured **after** the model load and batch-session init,
so it is what such a start leaves, not what it may spend.

## 5. Measuring the context cost on the board, before deciding how it should be allocated

`tools/orin_device_probe.cu --kv-growth` maps what one conversation's context actually costs, sized by the functions
the engine uses: `kv_pages_for`, `kv_elastic_reserve_bytes` and `kv_elastic_mapped_bytes` from
`include/strata/core/kv_backing.hpp`, which `src/core/layer.cpp` lays the elastic pools out with and
`src/core/mem_admission.cpp` prices a start with. It maps in the steps `--kv-grow` takes: `--kv-init` cells (16,384),
then doubling to `--kv-cells`, for `--kv-sessions` sessions, in the `--kv-format` asked for.

For each step it prints the arithmetic's figure and the board's side by side: the pages and MiB the arithmetic says,
the chunks mapped, the milliseconds the mapping took, `cudaMemGetInfo` before and after, `MemAvailable` before and
after, and whether the newly mapped region was written by a kernel and read back on the device. Nothing is mapped
before the plan is priced against `--kv-max-map-mib` and against `MemAvailable` minus `--kv-keep-free-mib`: a plan that
does not fit exits 2 having allocated nothing. At the end it unmaps every chunk, releases every physical handle,
releases the address range, and prints what `MemAvailable` and `cudaMemGetInfo` came back to — a mapping that is never
released is not a measurement, it is a change to the machine.

The qualification figure is two sessions at 262,144 cells each in INT8: 2,768,238,336 B per session, 5.15625 GiB
mapped. On a board whose RAM a loaded model is already holding, that number measures contention and not capacity, so
run it with nothing else using the GPU. What the figures decide is whether `--kv-grow` (which needs `--batch 0`) can
carry the two contexts on this RAM as it is, or whether the contexts have to be sized, resident, or preallocated
instead — which is the decision this document deliberately does not make without the measurement.

## What was not measured, stated plainly

- Nothing here was compiled for aarch64: this host has no aarch64 cross compiler and no clang, so the `ldar` /
  `stlr` / `dmb` sequences the Orin will get were read in the source, not emitted. The Orin build itself is the
  check for that.
- `generate.cpp` was not compiled as a CUDA translation unit (no CUDA toolkit on this host): no kernel was compiled,
  no sm_87 code was produced, and the `__CUDACC__`-guarded device branches of the headers it pulls in were not
  reached. What was done instead is `tools/check_cuda_source_syntax.py`: `g++ -fsyntax-only -std=c++20` over
  `generate.cpp`, `layer.cpp`, `session.cpp`, `mtp.cpp`, `expert_cache.cpp` and `mem_admission.cpp` with stand-in CUDA
  headers (declarations only), in both geometry configurations. That checks names, types and syntax - not behaviour.
  The cap block and the admission code were also compiled and *run* as slices against stub declarations
  (`check_uma_cap_block_compile.py`, `check_mem_admission_block_compile.py`), which is a behaviour check of the
  decision, not of the allocation: the real path (`session_init`, `cudaMalloc`, the pinned copies) was not run.
- `engine/CMakeLists.txt` was not configured here (no cmake on this host); its edit was checked for balanced
  nesting and quoting only.
- No model was loaded, no token was generated, no memory was measured, no throughput was compared, and no running
  service was touched. The cap's effect on speed on an Orin is unmeasured.

## What this branch has not done yet

The admission prices the K/V's growth; it does not yet *reserve* anything. `uma_slot_budget`
(`include/strata/core/uma_cache.hpp`) and `kv_elastic_*` now give the same arithmetic in both directions - how many
sessions a pool holds, and what a session will still have to map - and the ledger reads it, but no start commits
physical memory up front for a 262,144-token context. Whether it should is the open question this file's numbers
are the input to: upstream's `--kv-grow` maps 20 MiB per QSA layer at start and grows by 244 MiB more per layer as a
context reaches 262,144 cells, each step asking the expert cache to give up chunks first; a preallocated pool would
know the total at the cost of RAM that may never be used. On a 61 GiB Orin running production, which of the two
survives a second 262,144-token session is a measurement, and the Orin runs below decide it.

`--kv-resident` / `--kv-grow` and the elastic VMM ranges (`src/q4lite/q4_kv_elastic.cu`, `src/core/vmm.cpp`) are
upstream's and stay upstream's: no engine-owned KV pool, no physical preallocation of a whole 262,144-token
context, and no change to how sessions are placed, has been ported. Hybrid-state and image-aware checkpoints, MTP
drafter changes, sampling and context-fitting changes, and the OpenAI-facing serve layer have not been touched
either. Upstream already has its own MTP (`src/core/mtp.cpp`), its own prompt/checkpoint machinery and its own
serve layer, and the rule on this branch is to measure against those before replacing any of them.
