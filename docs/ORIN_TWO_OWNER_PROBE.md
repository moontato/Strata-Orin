# Experimental Orin two-owner execution probe

Base: `259e6e3ff575f55e4a06410f0405ffeafa929b93`. This is a diagnostic
native-engine path, not an OpenAI server mode or a release candidate. The
normal CLI/server path is unchanged unless `--orin-two-owner-probe` is supplied.

## What is implemented

- One native model/expert load, two persistent full session arenas, no batch
  slot session and no separate third execution session.
- Owner-specific QSA/GDN/PLE sequence state and separate prefill and verifier
  objects; both bind once to stable owner addresses. Shared immutable model
  weights, expert backing and residency table. Both session arenas stay alive
  while either graph set can run, including the backing for the device's
  shared immutable RoPE tables. PLE table I/O and caching are shared only with
  serialized use; mutable sequence fields and verifier handshake buffers
  are private.
- Both sessions initialized and reset, actual resident INT8 K/V ranges and
  device page-table identities checked,
  both prefill/one-row verifier paths warmed, before `OWNER_READY`. One-row
  `Verifier::run` plus `commit(1)` performs real target-model execution. Each
  phase synchronizes the CUDA device. No state copying between owners.
- Each request supplies a full history; exact extension reuses the selected
  owner's committed prefix, otherwise only that owner resets. Every generated
  token is committed before publication, including the last token.
- Strict startup admission prices both session arenas, pinned QSA staging and
  peak host RoPE staging. A second admission
  before allocating the execution objects charges private PLE workspace, both
  prefill estimates, and both verifiers' device arenas and mapped staging
  (counted using their initialization layout). It also charges 256 MiB per
  prefill and 256 MiB per verifier for driver/stream, graph and other backend
  startup overhead, 1 GiB in total. This is one conserved pool: an observed
  phase drop above its explicit price uses the pool, and unused explicit prices
  and increases in free memory do not refill it. The larger host or device drop
  is charged, since these are observations of the same integrated pool. The
  prospectively admitted total is unchanged. Before each phase, admission
  requires the floor plus all unfinished explicit prices and the remaining
  pool; a shortfall or an observed overrun aborts before READY. PLE, prefill, verifier initialization and
  verifier warmup have separate spend logs. Warmup has no explicit price and
  may include non-graph work. The allowance is policy, not a measured or hard
  CUDA allocation bound; the external active abort guard is mandatory.
- Runtime reserve checks at request, prefill chunk and periodic decode
  boundaries; external memory/timeout/owned-unit guards remain mandatory.
  A backend failure terminates the process rather than trying the other owner.

## Restricted configuration

Only Linux CUDA, one visible integrated SM87, native qwen4exp/q4_lite,
resident unrotated INT8 KV, zero dedicated expert slots, mapped direct miss
execution (all aliases verified), PLE, greedy text, serial execution. CPU miss
fallback is still the normal safe dispatch behavior, and request verifier
counters report it; do not claim all-GPU execution without inspecting them.
No MTP, other drafting, batch slots, parking, checkpoints, vision, dynamic KV
allocation, peer or split devices, or unsupported command line switches.
No new production service or HTTP path. Context is explicitly bounded to
2048..262144 per owner. A 262144 configuration intends 524288 physically backed
cells, split equally; neither four logical slots nor dynamic page allocation
is implemented. Capturing independent graphs duplicates scratch and may reduce
the net memory benefit. Memory estimates and allocation checks are not a
native proof of total residency or of zero allocations at runtime. In particular,
backend graph/scratch allocation timing must be measured on the board.

## Native invocation recipe (for a guarded runner, not unattended shell execution)

Host checks do not qualify this path on the board. The first run is an
explicit qualification run, not a service deployment.

Use the verified test binary and same model assets. Start with `CAP=8192`, then
262144 only after the small-context tests pass. Use a clean explicit environment
(no inherited experimental STRATA overrides); retain the existing board runner's
exclusive systemd unit, 32 GiB startup floor, 8 GiB active abort floor, monitored
privileged cleanup and timeout handling. Do not modify production files or restart
production automatically. Ensure a valid sudo authorization for the entire run.
Do not invoke this experiment through terminal/serve/server.py. Reuse the
existing Orin checkpoint runner's production-unit exclusion, exclusive unit,
memory monitor, watchdog and owned-unit cleanup; replace its HTTP stimulus
with the stdin/stdout exchange below. The unmodified HTTP runner does not
speak `OWN` and is not itself a probe runner.

```bash
# BIN and CAP are set by the guarded test runner.
# Start the binary with a clean environment, not the runner's inherited overrides.
# Preserve any other environment strictly needed by the verified board runner only
# after reviewing its effects on CUDA and the backend.
env -i PATH=/usr/bin:/bin HOME="$HOME" \
  STRATA_MEM_ADMIT=strict STRATA_MEM_RESERVE_GIB=8 STRATA_PREFILL_CPU_SHARE=0 \
  "$BIN" --orin-two-owner-probe \
  --pack /mnt/ssd/Strata/models/UD-Q4_K_XL/pack \
  --native /mnt/ssd/Strata/models/UD-Q4_K_XL/trunk40.gguf \
  --native-dense-gguf /mnt/ssd/Strata/models/UD-Q4_K_XL/trunk40.gguf \
  --ple-gguf /mnt/ssd/llamacpp_models/Qwen4-35B-A3B-UD-Q4_K_XL-00002-of-00002.gguf \
  --expert-profile /mnt/ssd/Strata/models/UD-Q4_K_XL/expert-profile.bin \
  --expert-cache-zero --no-prefill-borrow --max-context "$CAP" --kv int8 \
  --spec 2 --prefill 1024 --temperature 0 --pcie-mode direct --pcie-frac 1 \
  --adapt-swaps 0 --suffix-draft 0 --lookup-chain 0 --prompt-cache 0 \
  --conversation-cache-mib 0 --conversation-cache-slots 0 --vram-reserve-mib 8192
```

The probe accepts only those three `STRATA_` entries (with exactly the values
shown) and optionally `CUDA_VISIBLE_DEVICES`. Other `STRATA_`, `CUDA_`, and
`CUBLAS_` entries supplied by the runner are rejected by presence, including
empty and `0` values. Own-only builds may insert their recorded defaults before
main; those are not runner overrides. This covers debug, test and fault hooks
as well as optimization overrides. Other environment families are not screened;
the clean runner environment remains mandatory. Some
backend values may be cached during static initialization, so the check rejects
them rather than trying to clear them afterwards.

Keep stdin open and read stdout until `OWNER_READY 2 <cap>`; collect stderr
separately. `OWN <owner> <generation-budget> <comma-separated-token-ids>`
commits the prompt and generates exactly the requested count (no EOS stopping).
`OWNER_T <owner> <id>` is emitted per committed token. `OWNER_DONE <owner>
<prompt-count> <reused> <generated> <occupancy0> <occupancy1> <elapsed-ms>`
completes the request. `OWNER_ERR invalid_request` rejects invalid input before
GPU work. `QUIT` exits after synchronization. No other protocol commands.

## Required board acceptance tests

1. Native build and device self-test; confirm invalid options are rejected and
   normal text path still runs. Validate exactly two arenas and full range
   checks, both warmed paths, memory diagnostics and no third owner.
2. Alternate short owner A and B requests. For each owner, replay the same
   request sequence without interleaving, preserving the prefill/decode chunk
   boundaries, and compare token IDs. Test the same prompt in both owners,
   different prompts, and resetting one while keeping the other live. Compare
   fresh full-history replay separately: it can change prefill/decode chunking,
   so a difference is not by itself evidence of cross-owner contamination.
   Do not rely only on repeated-token prompts.
3. Validate generation at the capacity boundary and reject overflow without
   modifying either owner. Test a zero-budget full-history commit; it must
   really run prefill/verifier, not just modify bookkeeping.
4. If the 8192 run passes, repeat at 262144; fill both distinct owners close to
   capacity, generate their final tokens in alternating order, record actual
   occupancy 262144/262144, and compare last-token predictions with independently
   run reference histories. A zero-budget exact-history hit checks bookkeeping
   only; it does not independently prove GPU KV contents. Retain evidence of
   actual model computations near the boundary, RAM/swap, arena counts and
   output parity. Compare memory against like-for-like solo+two-slot baseline,
   with scratch/graph differences reported. Do not lower the memory floor.
5. Verify cleanup/recovery and preserve complete logs. Do not infer concurrent
   execution, numerical equivalence, memory savings or production readiness
   solely from a successful `OWNER_READY` or host tests.

## Host-only checks

```bash
g++ -std=c++17 -O2 -Wall -Wextra -Werror -Iengine/include \
  tools/test_orin_two_owner_probe.cpp -o /tmp/test_orin_two_owner_probe
/tmp/test_orin_two_owner_probe
python3 tools/check_cuda_source_syntax.py
python3 tools/check_mem_admission_block_compile.py
```

The helper tests cover environment and memory-gate boundaries and exercise a
fake synchronous backend, including simulated full capacity for both histories.
The syntax screen uses CUDA-header stand-ins;
neither proves native compilation, graph lifetime correctness, memory safety
on hardware, numerical equivalence or actual simultaneous full-context
occupancy. Further source review and native guarded qualification are required.
