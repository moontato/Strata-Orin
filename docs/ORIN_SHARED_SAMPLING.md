# A run's own sampling on the Orin shared serving route (opt-in)

`--orin-shared-kv` serves one model out of one shared K/V pool on an AGX Orin, one lease at a time. Until now every
lease drew greedy: the launch profile pins `--temperature 0` and the shared route's own launch check refuses any other
value (`engine/src/program/generate.cpp:4765`). With `--orin-shared-sampling` a request can name
its own sampling and the engine applies it to that request's run. Without the switch, nothing on that route changes.

This file is the contract of the switch: what it adds, what it refuses, and which parts have been run.

## Opt-in, and what stays byte-identical

| Engine started | Request names a sampling control | What happens |
| --- | --- | --- |
| without `--orin-shared-sampling` (the default) | any | the control is validated, then ignored, and no sampling frame is written - the route is what it was |
| with `--orin-shared-sampling` | nothing, or only a `seed` | no frame, and the run is the greedy run it would have been |
| with `--orin-shared-sampling` | something the draw would read | the run is given those parameters, for that run only |

`--temperature 0` stays in the launch profile either way: a run's temperature is no longer a process setting, so the
pin has nothing to conflict with. Flipping the default would need a measurement of what sampling costs on the board;
that measurement has not been made.

## The frame on the wire

```
S_CFG <slot> <generation> <seed> <temperature> <top_k> <top_p> <min_p> <min_keep>
      <penalty_last_n> <penalty_repeat> <penalty_freq> <penalty_present>
```

* Only when the engine has the switch on and the request named something the draw would read. One frame per request,
  answered `S_CFG <slot> <generation>` before that run's `S_RUN`; a refusal is `S_ERR stale` (the lease moved under
  it) or `S_ERR invalid_request` (a value outside the ranges below). A backend with no sampling path is refused the
  same way, at compile-safe runtime.
* Protocol version 1 is unchanged and `S_RUN` carries the same fields it always carried. A picture request stages with
  `S_IMG`, then `S_CFG`, then runs (`orin_shared_http.py`'s picture lane is untouched by this).
* Written by `Client.configure` in `terminal/serve/server_parts/orin_shared_wire.py`; read and applied by
  `serving_cuda::Adapter::apply_sampling` in `engine/include/strata/program/orin_shared_serve_cuda.hpp`.

## Ranges, checked at both ends

| Field | Accepted | Checked on the client | Checked in the engine |
| --- | --- | --- | --- |
| `seed` | 0 .. 2^64-1 | yes | yes |
| `temperature` | 0 .. 100 | yes (`orin_shared_wire.py`) | yes (`apply_sampling`) |
| `top_k` | 0 .. 64 (a wider integer is clamped to 64, not refused: 64 is the widest shortlist the sampler has) | yes | yes |
| `top_p`, `min_p` | 0 .. 1 | yes | yes |
| `min_keep` | 1 .. 64 | yes | yes |
| `penalty_last_n` | 0 .. 4096 | yes | yes, and against the window the serving lane actually allocated |
| `penalty_repeat` | 0.01 .. 100 | yes | yes |
| `penalty_freq`, `penalty_present` | -100 .. 100 | yes | yes |

The ranges are restated inside `apply_sampling` on purpose: a caller that builds parameters some other way cannot
install what the wire would have refused. `logit_bias`, `gumbel` and the sampler's `counter` are not nameable on this
frame and are zeroed before installation, so a run cannot inherit them from anywhere: the verifier sets the counter
from the window's own position (`engine/src/core/verify.cpp:5556`), and a device logit bias is not something a text
frame can point at.

## What a request names, and what the route sends

`serial_sampling` in `terminal/serve/server_parts/orin_shared_http.py` is the whole mapping:

| Request field | Engine field | Notes |
| --- | --- | --- |
| `temperature` | `temperature` | |
| `top_p`, `top_k`, `min_p`, `min_keep` | same name | |
| `seed` | `seed` | a seed is only sent when a draw would read it; when a frame is being emitted and the request gave `seed: -1` (OpenAI's "no seed") or no seed at all, the route draws a fresh 64-bit one, so two identical sampled requests are two draws |
| `penalty_last_n` | `penalty_last_n` | |
| `repeat_penalty`, `repetition_penalty` | `penalty_repeat` | one control, two spellings; naming both with different values is refused |
| `frequency_penalty` | `penalty_freq` | |
| `presence_penalty` | `penalty_present` | |
| `options: {...}` | as above | llama.cpp's spelling; a top-level field wins over the same field inside `options` |

Two defaults worth knowing:

* A penalty named without a window gets `penalty_last_n = 64`, the default serve's own request path uses
  (`terminal/serve/server.py`).
* At `temperature 0` a penalty is not ignored: the argmax kernel takes the window and the history
  (`engine/src/kernels/cuda/sampler.cu`, `sample_tokens`, the `p.greedy || p.temperature <= 0.0f` branch). So with
  the switch on, a penalty - even at temperature 0 - changes what the run writes. The same request without the switch
  changes nothing. That is the reason the switch is opt-in.

## The penalty window, and the landmine beside it

* `sample_tokens` calls `std::exit(1)` when `penalty_last_n > 0` and there is no history
  (`sampler.cu:1411-1415`). A window and a history are therefore installed as a pair or not at all. On this route the
  pair is installed in two places: at the frame, and again at the run's admission, where the serving lane refuses any
  window it has no buffer for (`orin_install` in `engine/src/program/generate.cpp`) before the sampler is reached.
* Upstream's rule (#4590, commit `ed76b12f9`: "the repeat, frequency and presence penalties count the tokens the reply
  has written, not the last tokens of the prompt") is followed here: the row the sampler reads is built from the cells
  this run wrote, with the token being fed included as the row's last entry, and no prompt cell in it
  (`strata::kernels::penalty_rows`, `engine/include/strata/kernels/sampler.hpp:122`). `STRATA_PENALTY_PROMPT` does not
  apply - there is no prompt tail on this lane to include.
* The row is staged on every step of a penalized run, including the prompt's last cell, because the buffer belongs to
  the lane and not to a lease: a row left by another lease would penalize this one.
* The buffer is `2 x 4096` `int32` - 32 KiB - admitted through `memory()`, charged through the same ledger as the rest
  of the serving lane's buffers, and freed before the graphs are freed. It is allocated only when the switch is on; a
  greedy lane keeps a null history pointer, byte for byte. What 32 KiB does to an admission witness on a board is a
  board measurement, and it has not been made.

## Where a sampling lives

Per lease, per run. A frame names the parameters for that lease's next run; the run's admission re-installs them from
the lease; `finish`, a cancel, a drop, or a reset returns the lease to greedy. The sampled draw happens after the
captured decode graph replays - recording captures a greedy argmax and `sample_tokens` refuses to allocate scratch on
a capturing stream - so the graph and witness counts a run reports are the same with the switch on or off. A run that
was not greedy, and any run that named a penalty, prints one line naming its slot, generation, prompt cells and every
parameter, so a non-greedy answer on the board is attributable.

One path a reader should know about: `Verifier::run` enters its head-sampling branch when the run is sampled **or** a
penalty history is installed (`verify.cpp:5552`, `hist_d_ != nullptr`), and that branch rebuilds the head's logits
(`ensure_full_logits` + `ensure_head_logits`, `verify.cpp:5553-5554`). So a penalized request leaves the bit-plane
head's pick-only fast path even at temperature 0. What that costs per token on an Orin is not measured here.

## What has been run, and on what

Development host only (no GPU, no model). Stand-ins are named so a reader can see what is real:

* `engine/tests/program/orin_shared_serve_test.cpp` - a CPU model with `Verifier`-shaped methods and a host sampler,
  built and run with `g++` (`tools/host_cuda_stand_in.py`): 36 checks in the four `S_CFG` test functions - the clause
  parsed field by field, every out-of-range value refused, a frame on a backend without a sampling path refused by
  name, a frame before a live lease refused as stale, and a backend that has the path called with the parameters the
  parser read. The file's other 43 checks pass unchanged.
* `tools/test_orin_shared_serve_launch.py` - the switch in both languages: the launch header declares it off, parses
  it from its own spelling and refuses it beside `--orin-shared-mtp-batch` (which already names its sampling per
  `S_BATCH` owner), and `generate.cpp` carries it in the order usage < armed < witness < carried < conflict with the
  witness print inside its own guard. A compiled stand-in of that launch shows the switch adds one line to stderr and
  nothing to stdout, in the plain, checkpoint and picture profiles, and refuses the switch named twice.
* `tools/test_orin_shared_serve_sampling_wiring.py` - `strata::kernels::penalty_rows` compiled and run (7 cases: an
  empty reply, a reply with a repeated token, a window narrower than the reply, the widest window the wire allows over
  a short reply, the greedy state, and a penalty at temperature 0 staying on the argmax path); 24 source-order checks
  over the serving lane and the adapter (buffer admitted before it is allocated, allocated before it is charged,
  charged before any run is installed, refusal before the sampler, history installed before the first step, rows
  staged before the step, `cudaFree` before the graphs are freed); and 11 mutations of the source - six in
  `generate.cpp`, five in the adapter header - that each make a check fail, including deleting the `set_history` call,
  which is the `std::exit(1)` case.
* `tools/test_orin_shared_serve_cuda.py` - the adapter's frame tests: growth, isolation, capacity, cancellation,
  shutdown, per-lease sampling and fail-stop pass against the CUDA-shaped stand-in, including a sampled run whose
  parameters reach the model and a stale frame refused.
* `terminal/serve/test_orin_shared_wire.py` (34), `test_orin_shared_http.py` (84), `test_orin_shared_lifecycle.py`
  (13), `test_orin_shared_bootstrap.py` (14): with the lane closed, ten requests naming temperature, `top_p`,
  `top_k`, `min_p`, penalties, seeds, `min_keep`, `penalty_last_n` and nested `options` all return 200 and no run is
  given a sampling; with it open, the mapped ten-field set is asserted per request, out-of-range values return 400
  and never reach the engine, a `top_k` above 64 is answered with 64 while `top_k: -1` is refused, an unseeded
  sampled request is given a fresh seed (four identical requests, four different seeds) while a named seed passes
  through unchanged, and a stand-in engine refuses to continue unless the request naming `temperature 0.7`
  and `seed 7` arrives as `S_CFG 0 1 7 0.7 0 1 0 1 0 1 0 0` before its `S_RUN`, then runs a second request that names
  nothing with no frame in front of it.
* `tools/check_cuda_source_syntax.py`: 16 compilations clean - `g++ -fsyntax-only -std=c++20` over `generate.cpp`
  with stand-in CUDA headers, in both geometry configurations. That checks names, types and syntax.

## What was not measured, stated plainly

* No sm_87 build. Nothing here was compiled by nvcc, no kernel was compiled, and the CUDA sampler was never run: the
  sampling code is reached on this host only through the host stand-in, which is a model shaped like `Verifier` and a
  host sampler written for these tests.
* No model was loaded and no token was sampled. The cost of a sampled run on an Orin - tokens per second, and the cost
  of the penalty rows staged and copied every step - is unknown.
* Sampling from a bit-plane LM head needs the head's logits rebuilt (`ensure_head_logits`): one extra head pass, one
  sampler launch and one stream sync per decoded token. That was read in the source and never timed. It is why the
  per-graph head-state fix (`#10774`, local `78a7caee2`) had to land first: without it a sampled run reads the logits
  another captured graph left behind, and nothing complains.
* The split top_k sampler takes device scratch, grown on demand and never shrunk: about 0.5 MB for the engine's
  <= 16 rows, up to 2 MB for the widest shortlist, about 4 MB per (device, stream) slot counting retired buffers
  (`sampler.cu:1270-1277`). When the memory is not there it returns null and the run uses the one-block kernel - it
  degrades rather than fails - and the split path is refused above 262,144 vocabulary entries (`kSplitMaxBlocks` x
  `kSplitBlockSpan`, `sampler.cu:643-645`). Which kernel a sampled run of this model actually gets on an Orin, and
  whether that scratch moves an admission witness, is unmeasured here.
* The picture lane, checkpoints and continuation were re-checked with the switch off. A run that stages a picture and
  samples has not been run anywhere.
* Tool-carrying requests: the parser path (`serve.frontend.OutputParser`, `declared_only=True`) and the continuation
  bypass are unchanged by sampling and host-tested against the shipped `chat_template.jinja`. Token parity of
  tool-carrying requests on the board, and whether a sampled turn's tool call is what the user wanted, remain open.
* Nothing in this file is a board result. The board gates for this switch - build, greedy parity with the switch on
  and with no control named, a sampled run's witnesses, the penalty landmine, cost, and the picture lane re-check - are
  listed in `plan/tmp/orin-sampling-plan-a08157441.md` and have not been run.
