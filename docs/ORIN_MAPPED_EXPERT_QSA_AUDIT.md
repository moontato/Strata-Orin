# Orin mapped experts, continuation evidence and QSA lifetime: source review

Source baseline: `09c62e9d7c9225efbb99ada4e3b0d0090411b93f`. The hardware
numbers below were supplied by the operator, not measured here. This review does
not establish the cause of direct-mode output variation or qualify any fix.

## Non-drafting native verifier

Native IQ pack admission requires `--native`, `--spec` at least 2, and prefill
(`engine/src/program/generate.cpp`, native pack check near line 6290). The old
`--spec 1` recipe in `ORIN_EXPERT_CACHE_ZERO_AB.md` was wrong and is corrected.

For the existing **CLI** comparison use `--spec 2 --suffix-draft 0
--lookup-chain 0`, no `--mtp`, `--draft`, `--draft-model`, `--spec-oracle`,
`--spec-follow` or tree/window overrides, and set `STRATA_SPEC_T_CYCLE=1`.
The first window is one row; the CLI's benchmark cycle forces subsequent windows
to one row (`generate.cpp`, `t_cycle` near 27880 and selection near 28157).
The verifier and its `drive_pool_multi` callback still execute. Check the emitted
window-size counts on the board. The cycle is a CLI benchmark control, not a
server option. Without the cycle, non-Q4-optimized CLI builds can use `spec` as
the initial width even with no drafter; do not infer one row from absent MTP.

For **serial serve**, use `--spec 2 --suffix-draft 0 --lookup-chain 0`, no MTP,
draft model, batch or request-level draft override. The no-drafter branch sets
`T=1` (`generate.cpp` near 25498); keep prompt-admission merging and experimental
window controls off and verify the observed widths. These are source-derived
settings; native execution remains to be verified. No new engine option is
needed for the CLI comparison.

## Direct mapped dispatch: findings and open questions

- The host pool groups identical routed IDs, assigns cache hits to kind 0,
  selected pinned misses to kind 1, and the rest to CPU. For direct mode the
  kind-1 plan carries `device_alias`; `Verifier` waits for plan A and readiness B,
  then calls the existing grouped GPU expert kernel (`expert_source.cpp` near
  5555-5774; `verify.cpp` near 3838-3878). The plan is dynamic data; the graph
  retains the plan-buffer address, not necessarily one immutable expert pointer.
- **Concrete robustness gap:** selection tests `pinned()` and `blob()`, but the
  later `device_alias()` result is placed in `P.ptr2` without a null check. A
  `pinned()`/alias disagreement can therefore send a null pointer to the GPU
  instead of falling back or failing. This does not establish that one occurred
  on the reported board. Validate all selected aliases or fail closed in a
  separately reviewed change; do not silently alter the reference path.
- The planner splits work between CPU and GPU and accumulates rows at their
  routed indices. CPU and GPU activation quantization and reductions have
  different floating-point contracts (`expert_source.hpp`, `ExpertDispatch`;
  cache startup warning in `generate.cpp`); changing their mix can change tokens.
  That explains why cross-arm identity is not guaranteed, but it does **not**
  explain run-to-run variation of an otherwise identical direct run.
- GPU-to-host doorbell payload precedes notification via a system fence in the
  device publisher. The verifier invokes `strata_load_fence()` after observing
  the ring and `strata_store_fence()` before plan publication (`verify.cpp`
  near 5337, 5363 and `publish_plan` near 5737). The ARM64 corrections in
  `strata/platform/cpu_relax.hpp` and `hy4flash_gguf/own.hpp` use outer-shareable
  store and load barriers; HY4 is a separate consumer, not proof of this whole
  verifier protocol. Ordered flag B in `core/flag_order.hpp` prevents an empty
  later DMA plan from passing an earlier copy. Direct mode does not issue those
  expert DMA copies, but still relies on the host/GPU plan and flag protocol.
  Source fences alone do not prove correct coherence on the tested CUDA/Orin
  mapping; trace/race reproduction on that board is required.
- The direct run's divergence is an observed issue, not a proven race. First
  remove suffix and other drafting, hold inputs, environment and kernel settings
  fixed, repeat and compare per-window routing IDs, plan pointers, outputs and
  logits. Compare direct with kernel-staged and CPU arms while tracking actual
  selected groups. Investigate alias validity, publication/flag ordering, source
  lifetime and kernel output initialization before modifying a kernel. Existing
  prefill staging and numeric differences remain in scope of the comparison.

Operator-reported zero-auto/direct/cache decode rates were 31.15/30.305/25.755
rows/s, but suffix speculation differed materially (2.73 versus 1.22/1.21
tokens per round), so those figures do not isolate expert dispatch.

## Exercising learned continuation without weakening ownership

Use the existing prefix-cache protocol with an adaptive policy and the same
rendered history, sampling and request serialization. Grow conversation A
until it has deeper checkpoints; issue an edited branch B that actually logs an
accepted learned target with `identity=fresh`. Save B's exact messages and the
actual assistant response. Immediately submit the genuine B continuation:
append that assistant response and a new user message without changing any
preceding tokens. Do not use an explicit sibling pin or substitute A's history.

Inspect the corresponding ordered request and engine logs: a successful
validated live match or deepest checkpoint of B should report
`identity=continuation`, an original depth and resume compatible with B, and a
nonzero retained target count. Prefer a continuation whose decision is
`no-deeper-checkpoint` or `short-replay`, so a positive target cannot be explained
solely by a new accepted observation on that request. Then interleave another
conversation, resume B again, and check the parked/taken path and target evidence.
Keep the exact request order, `RESUME`, target counts and victim logs; if source
selection or tokens differ, report the probe as inconclusive. Prefix compatibility
is a convention and cannot prove client identity. Learning on a sibling borrow
must remain fresh, not inherited from its donor.

The operator's 16 paired outputs matched; replay fell 208705 to 188342 tokens
and cumulative prefill 293.853 to 266.420 seconds. Three learned positions and
four adaptive victim decisions were observed, but all accepted observations were
fresh sibling borrows; learned-state persistence across continuations remains
unqualified.

## QSA lifetime blockers for the next increment

`qsa_state_init` allocates `host_step` and `host_pos` independently, can return
on a later failure, and registers an owning RoPE table in a process-global
per-device registry (`layer.cpp` near 954-1015; `native_rope.cu` near 145-178).
`session_init_impl` returns on a failed layer without unwinding earlier layers.
`session_release` currently visits `qsa_states[j]` rather than
`qsa_states[qsa_ord0 + j]`, releases only RoPE registration, and has no engine
call sites. A split-stage session can therefore miss its owner; pinned staging
is not released by this function. `mtp.cpp` separately initializes a borrowed
RoPE state and retries after failure by replacing `st_`, so blindly fixing only
session destruction leaves that path leaking. Streaming KV host allocations and
elastic pools have separate ownership and must not be freed using the pinned-step
allocator's rules. `QsaState` is also used in borrowed views; treating every
copied pointer as an owner risks double-free or a graph using freed storage.

No QSA ownership implementation was made in this review. Before doing so, define
which object owns each allocation, borrowed-state lifetime, exact device/context,
consumer graph/stream quiescence, failed-init rollback and idempotent teardown;
handle both session and MTP retry paths without freeing caller-owned device
arenas. Test every injected allocation failure, nonzero `qsa_ord0`, borrowed RoPE,
repeat release and live graph ordering. Host fakes cannot establish CUDA/HIP
synchronization or native device behavior; both affected backends require builds
and hardware qualification. Do not conflate this prerequisite with two-owner
shared-KV execution.
