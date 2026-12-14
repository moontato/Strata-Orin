# Adaptive checkpoint restoration: target-board finding and integration hazards

Status: audit and test requirements, not a fix. The operator reported the following run of
`c8a5063006628e6ac7472456194eb85945e65fbb`: 65,536-token context capacity, two slots, 1,129 actual resident experts,
six checkpoints and 4,096-token checkpoint cadence. Fixed and adaptive each completed 16 requests with 441,942 prompt
tokens, 233,237 reused, 208,705 replayed, and 12 checkpoint eviction events. Prefill was 291.880 s fixed and 292.009 s
adaptive; minimum `MemAvailable` was 13.198 GiB and 13.226 GiB respectively. The operator reported cold/replay
correctness and clean shutdown passing and zero adaptive learning events. These figures are not evidence of 262K
occupancy or a performance benefit. The underlying board artifacts were not rechecked in this source-only audit.

## Depth must belong to the selected source

In `engine/src/program/generate.cpp`, idle/eligible slot selection identifies `slot_source` and `slot_tokens`. On a
successful `copy_from_slot`, the main chain is cleared and only selected/shorter prefix checkpoints are copied or
moved from the slot. The subsequent `deepest_before_resume` scan of the main chain therefore no longer sees longer
checkpoints that the source slot had. For a parked-prefix borrow, the donor remains parked while only checkpoints
at or below `parked.tokens` are copied. Again, the later scan cannot see the donor's original deeper chain. The
learning predicate then requires `deepest_before_resume > resume`, so that information loss can prevent observation.
This explains a possible cause; the reported zero events do not by themselves prove which restore sources ran.

The fix must capture depth for the **selected** compatible source before its chain can be filtered, copied, moved,
pruned or invalidated. It must not use the outgoing main chain's depth when a slot or parked image wins. Whole RAM,
SSD and writer-held images, slot checkpoint and slot-live sources, main/live and lent-slot checkpoints, failed
copies, rejected images, and cvec/loop-key resets need explicit coverage. If a selected restore fails and falls back
to a cold read, no depth from that failed source may teach the new chain.

## Ownership is not derivable from a prefix alone

`ConversationCache::borrows` treats a match on a non-deepest checkpoint as a shared-prefix sibling under its stated
rules; its donor stays parked. In that case the new conversation must not inherit the donor's `policy_learned`.
The fallback when the donor cannot stay parked takes the donor whole, but that change of storage operation does not
by itself establish that the request is the same conversation: a fix must preserve the sibling decision across the
fallback, not merely check the final `borrow` boolean. Pinned-prefix and slot-source paths also need review. The slot
selection path currently chooses by token/image/steering compatibility, not a persistent client conversation ID;
a shared prefix alone cannot prove whether a request is an edit of that owner or a sibling. Conservatively dropping
unproven inherited targets is safer than silently adopting another owner's learned history, but its effect on which
observations may be learned and on the existing workload must be tested. This audit does not assert that an API-level
identity exists where none has been verified.

## Required evidence for the code change

- Adaptive-only diagnostics must state the selected restoration source, source's original chain depth, effective
  resume, replay length, and a learning decision or refusal reason. They must distinguish a new target, a repeat, a
  shallow target, capped/replaced targets, no deeper checkpoint, insufficient replay, sibling/ownership refusal,
  unavailable source and disabled policy settings. Counting an event only when target-vector size changes misses an
  insertion that replaces another target at the size limit.
- Record the actual length/index and relevant rule of each checkpoint evicted while adaptive mode is active, before
  moving or erasing the victim. Aggregate eviction counts alone cannot show whether the policy made a different choice.
- Exercise the real slot and parked restore paths with original depths greater than the selected resume; check the
  original depth survives the exact copy/move/prune sequence, then check decision and subsequent victim. Include normal
  borrow, borrow-to-whole-restore fallback, donor disappearance, copy/validation failure, two unrelated owners sharing
  a prefix, and no-deeper/short-replay/shallow/repeated cases. An isolated policy-helper test is not a substitute.
- Compare fixed mode against the existing baseline with the same successful 64K workload and harness. Check actual
  source selection, equal resident expert counts/settings, request completion, cold/replay correctness and clean
  shutdown; don't interpret different runtime settings as a policy comparison. The previous standalone harness files
  pin different qualification settings, so do not assume they represent this reported 64K run without checking the
  actual operator-used configuration.

No model, GPU, service or hardware test was run for this audit. Do not claim the adaptive bug fixed or the new
restoration behavior qualified until the real paths have been exercised.
