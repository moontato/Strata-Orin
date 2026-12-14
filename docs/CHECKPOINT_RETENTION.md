# Checkpoint retention: which checkpoint stays when a conversation's chain is full

`--prompt-cache N` is how many checkpoints one conversation keeps. `--prompt-cache-every`, `--prompt-cache-tail`,
`--prompt-cache-spread` and `--prompt-cache-root` decide **where a checkpoint is taken**; this document is about the
other question, which the engine asked and can answer only once the chain is over its budget: *which one leaves*.

## What upstream already answers

The positions come from upstream and are not duplicated here:

| | | |
|---|---|---|
| the periodic grid | `--prompt-cache-every N` (default 16,384, 0 = off) | `include/strata/core/prompt_checkpoint_grid.hpp`'s `next_periodic_checkpoint`: checkpoints sit on `anchor + k*every`, `anchor` is where the request resumed, and a checkpoint lands at the first chunk end at or past a grid point |
| the turn boundary | `--prompt-cache-root N` (default 2,048), `--turn-token` | `src/program/message_boundary.hpp`'s `message_checkpoint_boundary`: a prompt read from token 0 is checkpointed at the end of its system prompt, which every chat of that client shares, when that is at least N tokens |
| the tail | `--prompt-cache-tail` | one extra checkpoint at an existing near-tail chunk boundary; only one tail stays alive, and it is the first to leave |
| spread back from the end | `--prompt-cache-spread` | `conv_cache.hpp`'s `spread_victim`: keep the kept points thin geometrically, so an edit *d* tokens before the end reads about *d* again |
| a shared prefix that must survive | the request key `pin=N` (`ConversationCheckpoint::pinned`) | a pinned prefix is never the victim, however stale its stamp, and the root (index 0) is never the victim either |
| the plain rule | default | `conv_cache.hpp`'s `eviction_victim`: least recently used among the non-root items, the tail first, the item just saved never |

A checkpoint holds the conversation's running state at a position - `ConversationCheckpoint` carries `gdn`, `ple`,
`tails`, `dead` and `block_pos` beside the ids and image keys - so restoring one resumes the hybrid state, not only the
K/V. That part is upstream's (`src/core/conversation_state.cpp`, `src/core/conversation_snapshot.cpp`), and nothing
here changes it.

## What `--checkpoint-policy adaptive` adds

One rule, at one place: the index that leaves when the chain exceeds `--prompt-cache`.

The learned positions belong to the checkpoint chain that taught them. The active main session keeps its own state; each
batch slot keeps a separate fixed-size copy; a RAM-parked conversation carries its copy in `SavedConversation`, and the
process-local SSD entry carries it beside the session file while the process is running. A valid slot or whole parked
restore installs that owner's state before the next request can teach it anything; the host-K/V exchange saves the
outgoing owner's state too. A borrowed prefix from a sibling starts empty because its donor
remains a different conversation and keeps its own targets. At each request, targets deeper than the selected shared
prefix are pruned because that suffix did not belong to this prompt's history. A cancelled partial prompt read carries
the updated state into the slot that resumes it. A new/cold history, a steering-mode change, non-finite flush, slot reset,
or eviction drops the state with its owner. This avoids using one conversation's replay positions to choose another
conversation's victim.

The session-file and persistent SSD index formats do not serialize the policy state. A session read or an SSD entry
adopted after restart therefore starts empty and uses the plain rule until that process learns again. Fixed-size state
in a running SSD entry is not part of the file format or a promise of persistence.

It learns positions the engine already knows it needed. Before the request drops the checkpoints past its resume, it
records how deep the old chain went, but only when this request has a positive resume. If the chain held checkpoints
deeper than the selected `resume` (they do not cover this prompt's prefix) and the request had to read at least
`--prompt-cache-every` tokens on top of it, `resume` is then a position a later request diverging around here will reuse
from. The plain rule drops it first, because the checkpoint at it is the oldest. Adaptive keeps a checkpoint
at or near each such position and drops the one **furthest from all of them** instead (`conv_cache.hpp`'s
`adaptive_victim`).

Three limits, stated rather than assumed:

- at most **two** positions per conversation (`kMaxTargets` in `include/strata/core/checkpoint_policy.hpp`): a policy
  that retained everything it ever learned is a leak, not a policy;
- a position shallower than `--prompt-cache-root` (default 2,048) is not a target - that is upstream's own floor for
  what is worth a checkpoint at all - and the refusal is counted and printed, not swallowed;
- upstream's exemptions are untouched: never the root, never a pinned prefix, the tail first, never the item just
  saved. Ties break on least-recent use, which is the plain rule.

**What it does not do.** It is opt-in: no flag, no `STRATA_CHECKPOINT_POLICY`, and the retention is what the last
release did - and with nothing learned yet it is that rule item for item, so turning it on for a conversation that has
never had to replay changes nothing. It never takes a checkpoint another policy would not have taken, never restores
one, and cannot make state that was never saved. It is not a numerical change: which checkpoints a conversation holds
changes what a later request has to re-read, not what the model computes for a token it does read.

`STRATA_CHECKPOINT_POLICY=adaptive|fixed` is the same switch for a server started without editing its command line. An
unrecognised value is reported (`--checkpoint-policy adaptive1` prints that it is neither and keeps `fixed`) rather
than silently running something else.

## How it was checked (host, no GPU, no model, no serve loop)

- `src/program/conv_cache_test.cpp` (built by the CPU backend, and by any configure that builds tests) walks the same
  chain and the same stamps under both rules: with a target at the chain's deepest point adaptive drops index 2 where
  the plain rule drops index 5; a pinned checkpoint at a target is not the victim under either; a tail checkpoint
  leaves first under both; with no targets adaptive is `eviction_victim` item for item; everything-but-the-root pinned
  falls back to upstream's backstop; a one-slot budget keeps no policy.
- `src/core/checkpoint_policy_test.cpp` checks the learning itself and its value ownership: the switch (unset, `fixed`,
  `adaptive`, an unrecognised value reported), at most two targets ascending with repeats counted, positions below the
  floor refused and counted, distance to the *nearest* target, alternating conversations with different targets, a slot
  reassignment, a parked restore, a cancelled partial request, pruning after an earlier divergence, and a reset that
  cannot inherit the previous owner's state.
- `tools/check_checkpoint_policy_block_compile.py` slices the policy switch, the pre-prune chain-depth check, the recorded
  position and the retention choice out of `src/program/generate.cpp` at their own markers, compiles them against the real
  `conv_cache.hpp` and `checkpoint_policy.hpp`, checks that the main session, batch slots and parked images transfer or
  clear their owner state at the lifecycle boundaries, and runs 15 cases: policy off with a target already learned (the
  plain rule), `--prompt-cache-spread` keeping its rule when both are asked for, adaptive with nothing learned, adaptive with
  one and with two targets, a pinned one, a tail one, a one-slot budget, `STRATA_CHECKPOINT_POLICY` (including a value
  it does not understand), and five shapes of the record: nothing deeper than the resume, a re-read shorter than one
  spacing, a resume below the floor, the case that is recorded, and a cold token-zero read that must not learn from the old chain.
- `tools/check_checkpoint_policy_block_compile_negative.py` mutates a copy twenty-seven ways: the default or branch, the
  no-learning fallback, victim exemptions, target cap and floor, the record conditions, the untested-scope paragraph,
  ownership transfers and invalidations for slots, parks, restoration, exchange, borrowing, cancellation and reset,
  pruning a suffix the current request did not share, and retaining only the old chain's depth before pruning and on a
  non-cold resume. Each mutation must be named.

## What is not measured

No board, no model, no server. Nothing here shows that keeping a checkpoint at a replayed-from position saves a
replay on a Jetson Orin, or by how much: that needs the same conversation replayed twice on the board, once with
`fixed` and once with `adaptive`, with the `RESUME N` lines and the prompt-read times of both runs kept. What was
measured elsewhere - an adaptive retention policy on a different engine, with its own independently recomputed
schedule oracle - is not a measurement of this code on this hardware, and is not carried over as one. The default
stays `fixed` until a run like the above says otherwise.
