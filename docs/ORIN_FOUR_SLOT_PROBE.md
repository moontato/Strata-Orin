# Orin four-slot model probe

`--orin-four-slot-probe` is an opt-in native qualification protocol. It is not the HTTP server or a new scheduling default. It requires Linux CUDA, one integrated SM87 device, a native Q4-Lite pack, mapped experts with zero expert-cache slots, resident unrotated INT8 KV, 1,024-token prefill chunks, serialized one-row greedy verification and strict memory admission. It refuses unrelated options, environment hooks, MTP, vision, batching, streaming or elastic KV, adaptive policies and snapshot/restore.

## Storage and execution

One CUDA allocation holds 524,288 physical cells. At four cells per page that is 131,072 pages. Ten QSA layers each have four arrays: K and V INT8 codes and their FP16 scales. The total payload is 5,536,481,280 bytes (5.15625 GiB). Startup writes the entire payload before model work. This describes allocation, not occupied model context.

Those are the numbers the probe recorded on the 524,288-cell pool. `core::OrinSharedKvPool::physical_cells` in this tree is now 1,048,576 cells — 262,144 pages, and 11,072,962,560 bytes at the same 10,560 bytes per cell — with each lease still capped at 262,144 cells. No board run of the wider pool is recorded in this document.

Each of four slots has a private state arena (maps, RoPE, indexer, GDN, PLE history and execution scratch), private prefill and verifier objects, and a logical limit of 262,144 cells. All four views bind to the same K/V arrays at initialization. No graph pointer is rebound when ownership changes. The device map for each layer starts at `-1`; reset invalidates only that slot's maps and clears its private sequence state. It does not clear any shared K/V. KV append overwrites newly committed cells before attention can select them. The mode uses the ordinary paged resident Q8 prefill, select, append and attention paths, without grouped multi-owner append or KV streaming. Owners are serialized across all cooperating streams.

A request first checks the generation, exact committed prefix, and logical and physical capacity. There is no implicit eviction or replay after edits. It reserves all needed pages before writing a map or entering the model, installs only new map entries, and runs prefill up to the last prompt token. The verifier commits the last prompt token and each emitted token. It fences before publishing the new page ownership/history or sending any output. `DROP` invalidates the whole slot map and fences before returning pages. Uncertain device completion exits nonzero instead of reusing pages, destroying captures that might still run, or freeing backing under them. On clean exit graphs and views die before the shared allocation.

## Protocol

```
POOL_READY 4 524288 262144
NEW <slot>                                    -> POOL_NEW <slot> <generation>
RUN <slot> <generation> <new> <comma-ids>      -> POOL_T <slot> <token> (once per output)
                                               POOL_DONE <slot> <generation> <prompt> <reused> <generated> <occ0> <occ1> <occ2> <occ3> <ms>
DROP <slot> <generation>                      -> POOL_DROP <slot> <generation>
QUIT                                          -> EOF, zero exit on safe completion
```

Slots are 0–3. `new=0` can commit a prompt without publishing a token. The prompt must include all previous committed input and generated tokens for that slot. An exact history hit runs no model work. Errors are `POOL_ERR invalid_request`, `stale`, `prefix` or `capacity`; no output is sent for a refusal. Start another conversation with `DROP` then `NEW`. The transport is local stdin/stdout; it does not establish client identity.

## What the engine records

Before any graph is captured the probe reads every slot's page table back and prints `strata: four-slot binding: qsa_layers=10 payload_arrays=40 payload_bytes=5536481280 shared_slots=4 maps=4 logical_pages=65536 physical_slots=131072 maps_empty=1`; it refuses to start unless the ten K/V arrays of every slot lie inside the one payload, tile it exactly without overlap, are the same addresses in all four slots, and every map reads back empty. It prints `strata: four-slot payload touched bytes=5536481280` after the startup write of the whole root, `strata: four-slot spend …` for each stage of the 1 GiB backend allowance, `strata: four-slot commit slot=… old_pages=… new_pages=… nonidentity_new=… assigned_pages=…` per committed request, and `strata: four-slot dispatch slot=… cpu_entries=0 gpu_expert_groups=…`, the same mapped-expert witness the fixed two-owner run recorded. The harness requires a unique matching record for
every claim it accepts, and rejects a run where `nonidentity_new` is zero for a slot whose pages were assigned after
another slot's. The `four-slot spend` lines name startup stages only - the shared serving lane's checkpoints are not
among them: what a save or a restore costs is reserve-checked and printed as `strata: Orin serving checkpoint save
slot=… priced=… measured=…` and `strata: Orin serving checkpoint restore slot=… priced=… measured=…`, see
[CHECKPOINT_RETENTION.md](CHECKPOINT_RETENTION.md).

## How the host part was checked

| Check | Command | What it shows |
|---|---|---|
| Binding contract | `python3 -B tools/test_orin_shared_binding.py` | the shared-binding check accepts the intended four-slot layout and refuses a non-empty map, a wrong slot count, an array outside the payload, a slot naming a different array, a gap in the payload, a wrong payload size and a wrong capacity |
| Map transaction | `python3 -B tools/test_orin_shared_kv_transaction.py` | fence before publish, nonidentity growth published, a peer's map untouched, and five fail-stop cases (fence failure, map copy failure, unfenced ticket) each exiting 1 |
| Protocol parser | `engine/tests/program/orin_four_slot_probe_test.cpp` (`g++ -std=c++17 -Wall -Wextra -Werror`) | exact request grammar, trailing comma, oversized line, stale generation and bad slot refused |
| Session carve | `python3 -B tools/test_session_external_qsa_carve.py` | one 524,288-cell payload, four private views with no private K/V pool, and fail-stop on an incomplete map |
| Startup ledger, dispatch and workload | `cd <harness> && python3 -B -m unittest test_four_slot_harness` | spend charged before its work inside one 1 GiB pool, the READY/COMMIT/RESERVE/REUSE/RECLAIM ledger, the per-slot mapped-expert witness, recycling and differential comparison, and refusal of a mismatched record |
| Source rules | `python3 -B tools/check_orin_probe_rules.py` | `--orin-four-slot-probe` is listed, mutually exclusive with every other mode, and opt-in |

`tools/test_orin_shared_binding.py` and `tools/test_orin_shared_kv_transaction.py` compile the wrapper against the CUDA stand-in written by `tools/host_cuda_stand_in.py`: the CUDA names are declared, nothing is linked with them, and no CUDA behaviour is asserted. `verify_shared_binding` is pure pointer and size bookkeeping, so its seven refusals are its real contract on a host; `MapTransaction`'s ordering is exercised with injected fence and copy failures. The probe prints its `four-slot binding:` line from the same report the check builds, so a board run reports exactly what the host check proves.

## Qualification boundary

The separate `ea836511d` native smoke qualifies the backing, map and Q8 primitives, not model execution. `5f56aff8` remains the hardware-qualified fixed-owner rollback. The four-slot package requires model execution with four concurrent histories of 131,072 cells each, then two simultaneous histories of 262,144 cells each in the same process. Numerical controls use identical prompt IDs, committed prefixes and prefill schedules; an exact greedy match is not a logits comparison. The run reports physical backing, assigned pages, actual committed cells, and memory gauges independently. Host, CUDA and cgroup figures overlap on unified memory; they must not be added. The 32 GiB external startup floor, 8 GiB active reserve, checked 1 GiB backend allowance, swap observations and cgroup cleanup are part of the gate.
