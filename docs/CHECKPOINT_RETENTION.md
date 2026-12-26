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

The request protocol does not establish a persistent client conversation identity. After token, image and execution-mode
validation, adaptive mode follows the parked cache's continuation convention: a match on a live state or its deepest
checkpoint continues that source's learning, retaining only targets at or below the selected resume. A shallower
checkpoint match is ambiguous and starts fresh. An explicitly borrowed sibling or pinned-prefix branch also starts
fresh, including when a borrow falls back to taking its donor's storage whole. A slot-read applies the same convention.
A fresh branch can still learn its own replay position from the source's original depth. Full-prefix matches cannot
prove client identity: a client may submit a sibling with the same complete prefix, which this convention cannot
distinguish from a continuation. Fixed mode is unchanged.

The session-file and persistent SSD index formats do not serialize the policy state. A session read or an SSD entry
adopted after restart therefore starts empty and uses the plain rule until that process learns again. Fixed-size state
in a running SSD entry is not part of the file format or a promise of persistence.

It learns positions the engine already knows it needed. Before the chosen source chain is filtered, moved or pruned, it
records how deep that chain went. If the source chain held checkpoints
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

## Separate opt-in shared-KV serving path

The serialized four-slot Orin serving adapter also has an independent checkpoint chain. It is disabled unless the
engine is launched with `--orin-shared-kv --orin-shared-checkpoints --checkpoint-policy adaptive`; its optional
bounds are `--orin-checkpoint-interval N`, `--orin-checkpoint-slots N`, `--orin-checkpoint-min-target N`, and
`--turn-token T` (the serving bootstrap passes it as `--orin-turn-token T`). The
web-server and normal serving defaults do not enable it. The adapter keeps records and learned targets per slot and
resets them on drop/reuse, so a slot generation cannot inherit another lease's history. This is not the parked or
SSD conversation cache described above and does not change their checkpoint schedule.

### Where that chain takes a record

`--orin-checkpoint-interval N` spaces ordinary snapshots and `--orin-checkpoint-min-target N` says how deep one has
to be to be worth keeping. A chat-turn boundary is judged by neither, and `--turn-token T` (default 248045, the
token the Qwen chat template opens a turn with; a negative value asks for no boundary record) decides where those
sit. It is the same token `--serve` reads when it splits a prompt read at the last turn boundary and checkpoints
there (`src/program/generate.cpp:25772-25779`), and the same search its batch read makes
(`src/program/generate.cpp:23440-23445`).

* A prompt read finds the last turn-opening cell strictly past the cells it reuses, and the prefill chunk that would
  cover it stops there: `preflight` sets `turn_at_` and `prefill_unit` clamps its end to it
  (`include/strata/program/orin_shared_serve_cuda.hpp`). The cell after the boundary is still read the way it
  always was - by the unit that finishes the prompt - so the run still ends with a real next token for `decode()`.
* The record taken there names `next = -1`: nothing was ever decoded from that cell, and `-1` is what says so.
  `select()` will not hand such a record to a request whose prompt covers all of its cells, because that run would
  go straight to `decode()` with an owner holding no next token. A boundary record may stand only for a prefix a
  request still has to read.
* Why the boundary rather than the end of the turn: the HTTP route sends the next turn's prompt with this turn's
  reply re-rendered - a thinking answer arrives stripped of its reasoning, often with a newline added - so the cells
  a record at one turn's tail names are cells the next turn does not send again. A record at the boundary names what
  every later turn of that conversation sends again, which is what `--orin-shared-prefix-cache` and a named lease can
  reuse.
* A boundary is not judged by the interval or by the depth floor - a first turn 39 cells long has a reuse point at 39
  cells, and waiting one interval past the newest record would leave the shortest conversations with no record at all
  - but it must be deeper than the chain's newest record, and `--orin-checkpoint-slots` bounds the chain exactly as
  it always did. Which older record leaves is still the retention rule above.
* A boundary that falls inside a picture is not a boundary: the save is refused and said, the same check a record at
  a run's tail already had.

### A checkpoint that cannot be taken is skipped, said, and ends nothing

Two answers from the model side used to end the request they were asked about.

| The answer | What used to happen | What happens now |
| --- | --- | --- |
| `checkpoint_admit` will not take a record at this position | the adapter returned false, `finish_run` returned false, and the engine fail-stopped | the skip is printed, the request completes, and the conversation's next turn reads from the chain's last record |
| `checkpoint_save` agreed and then could not perform | the same | the same |

What stays fatal is the adapter's own inconsistency - a history entry or a pool page it cannot name - which is a bug
in this file, not a cost the model side declined. The engine follows its own batch read, which already treated a
turn-boundary checkpoint this way: "A save that fails is said and the slot goes on without it (the turn after it
reads more)" (`src/program/generate.cpp:21519`, printed at 21539-21541).

The price a record would cost is now verified against the system's reserve (`STRATA_MEM_RESERVE_GIB`, else the larger
of 8 GiB and 8% of RAM - `include/strata/core/mem_admission.hpp:54-61` read at `src/core/mem_admission.cpp:21`) and
is no longer charged to
`backend.remaining` - the allowance the engine's *startup* allocations were permitted to spend, drawn down as startup
spending lands. A mid-conversation snapshot has no claim on that allowance, and asking a runtime save for it is how
every later save fails forever: once the startup spend has landed, `remaining` is smaller than any checkpoint price.
What a save really cost is printed beside what it was priced for (`priced=... MiB measured=... MiB ... over_price=1`),
which is the number a board run needs to see.

Reading a record back is accounted the same way. A serving restore used to be charged with `charge("checkpoint
restore", ...)`, and `BackendSpend::charge` (`src/program/orin_two_owner_probe.hpp:46-63`) is a startup ledger: it
takes the larger of the host and device drops between two system-wide readings, subtracts what the step was priced
for, deducts the rest from `backend.remaining`, and answers false when that rest is more than the allowance has left
- which prints `EXCEEDED`, sets the failure, and fail-stops the serving path. It also gated the restore on room for
`price + backend.remaining`, the same gate that made every later save fail. A restore copies host buffers beside
itself - the saved IDs twice, the state vectors, the page receipt - and it cannot see anything else the system copied
in the same moment, so what that ledger deducted included whatever the OS did while the restore ran: a page cache
filling, another process on a unified board.

What that looked like on a board: the checkpoint ABC matrix run of candidate 27c91c7 (307 s, engine exit 0, log
sha256 `ad1b97aeb8897f040347ab83f02f1abfe10849150abfc4f1cc268a25a03abb1c`) printed 61 `four-slot spend` lines. Its 7
checkpoint restores were priced at 66,281,516 bytes each and measured 63,922,176 to 73,834,496 - 14,593,872 bytes of
the total unpriced - and `backend_remaining` fell from 1,073,741,824 at the first line to 877,382,148 at the last:
83,427,328 bytes of that from the startup stages, 98,338,476 from the 40 saves, 14,593,872 from the 7 restores. No
`EXCEEDED` line appears in that run, and none has been seen at a restore: a bounded matrix does not reach the end of
the allowance, a server that keeps serving can, and what the answer ends is the process, not the request.

The restore now asks the same reserve question a save asks, and prints what it cost on the same fields. A "no room
past the reserve" is still a refusal there - unlike a save, a run cannot read a record halfway - and it fails closed
the way any refused restore does: the adapter's map transaction fails with `serving checkpoint state restore`
(`src/program/orin_four_slot_cuda.hpp:158-160`, called at `src/program/orin_shared_serve_cuda.hpp:280`). A restore the
model side refuses, or whose asynchronous save never completed, fails closed as before. What no longer fails anything
is a facts reading that disagrees after a restore already worked.
`tools/check_orin_serving_checkpoint_accounting.py` reads the rule out of the source: no callback
the serving adapter runs per request may call `charge()` or name `backend.remaining`; its negative twin stages the
charge put back, plus 14 other accounting defects, and requires the guard to name each one.

A serving restore validates the saved IDs and physical page identities before beginning a transaction. It clears
the unused device page-table suffix and waits for completion before returning those pages to the physical ledger.
The same saved GDN buffer is joined before a background copy can be moved into a record, read for restore, evicted,
or released. A failed or exceptional asynchronous completion is fail-stop for the opt-in serving path. Saved IDs,
state vectors, page IDs and the restore's temporary suffix-page receipt are covered by memory admission, and the
restore's own cost is reserve-checked and printed. The host suite checks the
ledger and adapter with a CUDA stand-in and checks the source ordering; it cannot establish device completion or
model-state parity.

The accompanying sealed board package has a dedicated checkpoint stage separate from the default capacity stage.
It requires a fresh exact-prompt replay comparison at full physical occupancy, adaptive target persistence,
page-reuse witnesses, survivor parity, memory sampling and clean shutdown. A package rehearsal is not a board run.
No numerical or Orin qualification is claimed until that stage passes on the target with the built source and model
hashes retained.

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
- `tools/test_orin_shared_checkpoint_manager.py` (mode `turn`) drives the chain itself: `next = -1` is accepted and
  `next = -2` is refused as a broken record; `select()` refuses a `-1` record whose cells the prompt covers entirely
  and takes the shallower one instead; a boundary is saved at 39 cells with `interval 100` and `min_target 1` set;
  a boundary shallower than the newest record is not; and a chain of boundary records still evicts over its cap and
  still restores, abandoning the records deeper than the one it resumed from.
- `tools/test_orin_shared_serve_cuda.py` drives the adapter the way the pump drives it. Mode `turn` runs four turns of
  one conversation through preflight, prefill units, decode and finish: the first chunk stops at the turn header
  (cells 7 of 8) and a record stands there; the second turn re-renders the reply, resumes from that record at 7
  cells, and decodes only after a prompt cell has been read; a boundary save the model side refuses (cells 15) and a
  boundary save it cannot perform (cells 20) are both printed and both leave the turn intact and the chain at
  `{7, 12}`. Mode `admit-skip` does the same for a record a completed run asks for, with `turn_token < 0` so the run
  ends the ordinary way: a refused admission (cells 4) and a failed save (cells 7) are printed, the runs finish, and
  the record that did land (cells 5) is the one later turns resume from.
- `tools/test_orin_shared_serve_vision.py` (mode `turn-picture`) names the image placeholder as the turn token, which
  is the only way to put a boundary inside an image span on purpose: the save is refused and said, no record ends
  inside the picture, and the turn finishes with the record its own tail earned.
- `terminal/serve/test_orin_shared_bootstrap.py` checks that `--orin-turn-token` reaches the engine command only with
  `--orin-shared-checkpoints`, that the CLI refuses it before any engine starts otherwise, and that an unset flag
  leaves the engine's own default untouched.

## What is not measured

The turn-boundary records above have never been taken on a board. No `turn_boundary=1` line, no `checkpoint skipped`
or `was not saved` line, and no `checkpoint_reserve` diagnostic has been read out of a live engine; no token has been
sampled on this lane with a checkpoint chain enabled; no reuse depth, prompt-read time or checkpoint cost has been
measured for a conversation that resumed from a boundary record; and the reserve-based price check has never been
compared with what a save costs on 32 GiB of unified memory. No `checkpoint restore slot=... priced=... measured=...`
line has been read out of a live engine either - the restore's cost accounting is new source with a host check, and no
restore has been timed on hardware. What the host checks establish is the rule and its
failure paths, with a CUDA stand-in and no model.

The host checks above ran with no board, model, or server: No board, no model, no server. The operator subsequently
reported the 65,536-capacity fixed/adaptive run recorded in `docs/ORIN_ADAPTIVE_RESTORE_AUDIT.md`; it predates the
restoration-depth change and observed zero learning events. This change has not been tested on a board. Nothing here shows that keeping a checkpoint at a replayed-from position saves a
replay on a Jetson Orin, or by how much: that needs the same conversation replayed twice on the board, once with
`fixed` and once with `adaptive`, with the `RESUME N` lines and the prompt-read times of both runs kept. What was
measured elsewhere - an adaptive retention policy on a different engine, with its own independently recomputed
schedule oracle - is not a measurement of this code on this hardware, and is not carried over as one. The default
stays `fixed` until a run like the above says otherwise.
