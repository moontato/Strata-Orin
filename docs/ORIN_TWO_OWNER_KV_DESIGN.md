# Two-owner full-context KV integration design

Status: design only, based on `c8a5063006628e6ac7472456194eb85945e65fbb`. No engine implementation or GPU validation
is claimed here. This work is separate from adaptive-checkpoint qualification and does not change its fixed reference.

## Contract

The optional configuration must admit **two simultaneously resident, independent conversations**, each capable of
262,144 tokens, with no third full-context main-model KV allocation and no KV overcommit. Both owners may be active
in the existing two-slot batch scheduler; serialization of all active work through one slot is not a substitute for
this contract. A parked conversation that retains an owner is one of the two. Admission of a third owner must fail
without disturbing either existing owner. There is no implicit eviction, page reclamation from a live owner, or
allocation of KV backing during normal prefill, decode, verification, rollback or restoration.

The reusable main execution state is **not a third conversation**. When it reads or restores a prompt it must use
one of the two existing owners' main-model K/V backing, assigned before work starts. A separate full-context prefill
or snapshot staging K/V image is not allowed. Non-KV working buffers, recurrent/indexer state, draft state, graph
resources, snapshots and any pinned host copies still need their own explicit budgets; eliminating the third KV
backing does not eliminate those allocations.

## Starting points and allocation boundary

Today `engine/src/program/generate.cpp` initializes a solo `SessionState ss` and, for `--batch 2`, two separately
initialized slot sessions. `engine/src/core/session.cpp` carves the supplied arena and `engine/src/core/layer.cpp`
initializes QSA backing within it; `session_release` is not the root-arena owner. `copy_to_slot` and `copy_from_slot`
transfer state between the main session and slot sessions. Merely putting those three arenas in a common allocator
still requires three full-context backings. `--kv-grow` currently requires batch zero and is not this design.

Split the session layout into explicitly owned full-context main-QSA K/V arrays and the remaining session/working
state. The bank owns exactly two sets of full-capacity backing for every supported main QSA layer and array; session
and prefill views are non-owning. The `QsaState` layout also includes page tables, indexer and other per-session
state: classify and budget each member individually rather than aliasing the whole session arena. The bank records
root allocation handles, per-owner ranges, device and layout, and must free each root exactly once after all views,
graphs and streams are retired. Interior pointers must never be freed as allocations.

Use the actual geometry and format calculations in `engine/include/strata/core/kv_backing.hpp` and the layout in
`qsa_state_init`, including alignment and granularity. The previous source arithmetic for Q4-Lite INT8 main-model
QSA alone was 2.578125 GiB per 262K owner, 5.15625 GiB for two; it is not a board measurement and is not a total
service-memory estimate. Do not use this estimate as a hardcoded allocator size or claim it predicts target fit.

At startup, calculate the complete two-owner worst-case allocation, include all separately required state and
UMA/host copies, and run existing strict admission against committed physical backing, not just reserved virtual
addresses. Allocate and commit all guaranteed backing before accepting a request. Fail the startup atomically if any
allocation, mapping, access setup or initialization fails; unwind partial resources and do not expose a one-owner
service as meeting the contract. No allocator fallback may silently create a third full-context backing. A test must
instrument the device allocation and mapping APIs, not infer commitment from address reservation or host tests.

## Binding and scheduler changes

1. Introduce an explicit owner table of exactly two entries, with generation-tagged handles and states such as free,
   reserved, active and poisoned. A request must acquire an owner before it writes any per-conversation state. Keep
   owner identity and checkpoint/learned state attached to that owner; a shared prefix is not proof of identity.
2. Initialize the two batch slots using the two owners' stable K/V ranges. Carve the main prompt execution state
   without a third full-context main-QSA allocation. Its selected view points at the chosen owner's ranges. Per-owner
   recurrence/indexer and other mutable conversation state must also be selected correctly: sharing K/V alone is not
   enough to preserve independent conversations.
3. Prefill directly into the selected owner, including the first prompt. Replace the relevant main-to-slot and
   slot-to-main K/V copies with a well-defined binding/ownership transition. Copies of smaller running state may remain
   only if their source, destination, synchronization and allocation costs are explicit. A slot already running work
   cannot have its backing rebound or handed to another request.
4. The scheduler must refuse a third owner rather than overwrite, park-evict, or borrow a backing in use. Define
   cancellation, completion, parked retention and explicit release so no handle or in-flight operation survives a
   generation change. Existing serialized snapshot/checkpoint caches are separate resources and cannot silently
   manufacture a third live context under this mode.

## Graphs, speculative execution and synchronization

`SessionGraphs`, verifier batch/commit captures and MTP capture paths embed addresses. Binding a C++ pointer after
capture does not update graph kernel arguments. An initial implementation should construct stable per-owner views and
capture the necessary owner-specific main/verification/commit/MTP graphs before serving, or prove an equivalent
prebuilt graph-update scheme. Graph capture, recapture or allocation on each owner switch would violate the normal
operation contract. The exact graph set and any per-owner scratch must be enumerated and included in admission.
Changing only the QSA page table is not a proof: audit every full-resident, streaming, indexer, prefill, verifier,
MTP and snapshot consumer for its actual pointers and layout. The two slot graphs must continue to work together.

Before changing a binding or releasing an owner, drain all streams and graph executions touching it, including
prefill, decode, draft, verifier, deferred commit, snapshot/restore and asynchronous transfers. Hold the same owner
through speculative verify, accept/reject and rollback; rejected suffix rows remain its property until those operations
finish. Publish a binding only after its initialization and ordering events complete. A transfer or device error
must poison the owner or stop the engine; never hand partially written backing to another conversation. Prove ordering
with explicit stream/event tests and failure injection, not host-side locks alone.

Restores validate the full image before device writes and write directly to the selected owner's backing. If a restore
fails after writes begin, do not continue from the partial state. Keep existing snapshot/parking semantics unless the
new mode explicitly refuses an unsupported combination; preserve vision and MTP on existing paths. A first opt-in
implementation may refuse unsupported combinations in the new mode, but must not silently degrade or modify default
inference, batch-zero, `--kv-grow`, other model families or other backends.

## Acceptance gates before board qualification

- Host tests for layout overflow, alignment, two-owner admission, third-owner refusal, stale generations, partial-start
  unwind, single root teardown, and unchanged default selection. Add source/wiring guards only as a supplement.
- Backend tests of physical commitment and allocation hooks, direct owner prefill, two active slots, independent recall,
  out-of-order completion, cancellation, reuse and shutdown. Exercise graph captures against both owner addresses,
  MTP accept/reject/rollback, snapshots and restores, error poisoning, and parking ownership. Run each backend touched.
- Differential checks against the existing default path, including batch zero and supported vision/MTP modes. A CPU
  ownership model does not demonstrate graph safety, full physical allocation or model correctness.
- On an authorized exclusive target-board window, measure actual committed/resident memory and headroom, verify strict
  admission and failure cleanup, and exercise both owners to 262,144 tokens with concurrent scheduling and independent
  recall. Report the actual model, build, settings, measurements and any untested paths. Do not infer performance from
  source arithmetic or the 65,536-capacity checkpoint qualification.
