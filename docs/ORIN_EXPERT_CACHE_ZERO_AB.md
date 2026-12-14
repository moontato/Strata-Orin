# Zero dedicated expert cache: Orin A/B settings

`--expert-cache-zero` is an explicit, single-GPU override. It forces the primary
expert cache to zero even if `--expert-cache auto` or a positive count was also
given, independently of argument order. An expert profile is still loaded. With
no override, profile loading keeps its existing rule: `--expert-cache 0` means
automatic sizing. The override rejects layer splits, a peer device and helper
expert caches. It does not promise that registered host experts are mapped,
GPU-addressable or computed by the GPU; it does not disable staging buffers,
weights, prompt scratch or other GPU allocations. The startup line confirms the
primary cache has zero slots and zero cache bytes, not zero GPU memory use.

This is a test recipe, not a hardware result. Compile the candidate natively on
Orin before running. Use the same board, binary, profile, tokenized prompt, and
memory guards in all arms. The checkpoint harness under
`/workspace/plan/orin-upstream-checkpoint-ab-c8a506300662/` is pinned to an older
commit and batch/spec settings; do not claim it directly tests this candidate or
remove its safety gates. Reuse its workload assets and operator-approved guard
procedures, not a new benchmark framework. Stop if the existing memory/production
service guards fail. No service needs to be modified.

For a single-request, non-MTP text comparison, an operator can use the existing
CLI generation path and the same pretokenized workload fixture for each arm. Set
`BIN` to the native **generate executable**, `PROFILE` to the existing absolute
expert-profile path from the validated saved configuration, and `TOKENS` to the
same existing token-ID fixture, with enough room below 65536 tokens for the 128
new tokens. Those paths are machine-specific and are not invented here. Verify
they exist and record their hashes. The listed model paths
are the operator-supplied paths, not verified on this host.

Use a clean, identical environment in each run, with these explicit settings:

```sh
export STRATA_ROUTE_TAIL_SKIP=0 STRATA_ROUTE_TAIL_RENORM=0
export STRATA_ROUTE_RESIDENT=0 STRATA_ROUTE_PRIOR=0
export STRATA_ADAPT_FETCH=0 STRATA_PCIE_BALANCE=0
export STRATA_VERIFY_DEVICE_PLAN=0 STRATA_VERIFY_DEVICE_HITS=0
export STRATA_SPEC_T_CYCLE=1
```

Unset any other inherited experimental routing or draft controls, and record the
actual environment. Use these common arguments, with no `--serve`, `--batch`,
`--mtp`, image, peer, or split options:

```sh
COMMON=(
  --pack /mnt/ssd/Strata/models/UD-Q4_K_XL/pack
  --native /mnt/ssd/Strata/models/UD-Q4_K_XL/trunk40.gguf
  --native-dense-gguf /mnt/ssd/Strata/models/UD-Q4_K_XL/trunk40.gguf
  --ple-gguf /mnt/ssd/llamacpp_models/Qwen4-35B-A3B-UD-Q4_K_XL-00002-of-00002.gguf
  --expert-profile "$PROFILE" --tokens-file "$TOKENS"
  --max-context 65536 --kv int8 --prefill 1024 --no-prefill-borrow
  --max-new 128 --spec 2 --suffix-draft 0 --lookup-chain 0 --adapt-swaps 0 --stats
)
"$BIN" "${COMMON[@]}" --expert-cache-zero
"$BIN" "${COMMON[@]}" --expert-cache-zero --pcie-mode direct --pcie-frac 1
"$BIN" "${COMMON[@]}" --expert-cache 2048
```

The first and third arms leave the existing automatic PCIe share and mode alone;
the second requests direct mapped execution for the selected miss share. The
single-row verifier (`--spec 2`, no drafter, with the CLI-only
`STRATA_SPEC_T_CYCLE=1`) exercises the existing verify-window PCIe path and its
counters; it is not an MTP test. Native IQ packs reject `--spec 1`. Do not set
`--spec-oracle`, `--spec-follow`, a draft model, MTP or other window overrides.
Confirm the window-size trace and actual rounds on the board; this recipe has
not been hardware-qualified.
Check the startup log for the actual cache slots, prefill chunk, registered arena
and alias availability. A native profile can result in a different physical slot
count from the requested 2048; report the actual number and bytes. If the model,
profile, configuration or input is refused, stop and retain the error rather than
substituting settings. This recipe is not hardware-qualified here.

## Existing counters and limitations

- CLI `verify window`: CPU experts are **distinct expert jobs per layer-window**
  and **routed token/expert entries per layer-window**. These are different units.
- CLI `pcie experts`: **distinct selected GPU miss groups per layer-window**, not
  bytes and not a count of cache-resident experts. Its mode can be direct mapped,
  a copy kernel, or DMA. It does not prove every expert has an alias or every miss
  went to the GPU. The planner has capacity and eligibility limits.
- The expert-cache hit statistics concern lookups / routed entries in the paths
  where they are collected; they are not interchangeable with the distinct PCIe
  groups. Check whether a particular line is emitted for the chosen path.
- Prefill `experts_streamed` counts expert blobs copied host-to-device, not bytes;
  its `experts_dma` subset counts copies directly from pinned memory. These are
  prompt counters, not decode transfer volume. They omit other data movement.

Save complete startup and output logs, per-arm wall time, tokens and correctness
results, `MemAvailable` minima and post-exit recovery. Same quantized model bytes
and router settings do not imply bit-identical CPU and GPU floating-point
arithmetic. No existing counter listed here measures physical residency or total
memory-controller traffic. Compare outputs and report these limitations rather
than claiming direct mode is all-GPU or that shared backing is qualified.
