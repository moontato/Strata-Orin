"""The shared route's own record of its runs: what it reports, and what it refuses to invent.

These are host tests of the record alone (server_parts/orin_shared_metrics.py); the HTTP routes that read it are
covered in test_orin_shared_http.py against a running handler.
"""
import json

import pytest

from server_parts.orin_shared_metrics import OrinMetrics, SLOT_LIMIT
from server_parts.base import RATE_MIN_SPAN_S, RATE_WINDOW_S


class Clock:
    """A clock a test moves by hand, so a rate is a number the test chose and not a race."""

    def __init__(self, at=1000.0):
        self.at = at

    def __call__(self):
        return self.at

    def advance(self, seconds):
        self.at += seconds
        return self.at


def record(clock=None, **extra):
    return OrinMetrics(model='test-model', context=262144, output_cap=262144, clock=clock or Clock(), **extra)


def run_to_end(m, *, prompt=10, max_new=8, tokens=4, reused=3, finish='length', first_at=2.0, last_at=6.0):
    """One whole run on a scripted clock: read the prompt, take the first token, write `tokens` of them, finish."""
    row = m.begin(prompt_tokens=prompt, max_new=max_new, request_id='chatcmpl-one')
    clock = m._clock
    clock.advance(0)
    m.first_token(row)
    for step in range(1, tokens + 1):
        clock.advance(1.0)
        m.step(row, phase='answering', generated=step)
    m.finish(row, finish=finish, prompt_tokens=prompt, reused=reused, generated=tokens,
             reasoning_tokens=1, prompt_ms=first_at * 1000, decode_ms=last_at * 1000,
             first_engine_token_s=first_at, timings={'prompt_ms': first_at * 1000, 'decode_ms': last_at * 1000,
                                                     'predicted_n': tokens})
    return row


# ------------------------------------------------------------------ the live state

def test_a_run_moves_from_reading_to_generating_and_leaves_nothing_behind():
    clock = Clock()
    m = record(clock)
    row = m.begin(prompt_tokens=12, max_new=64)
    live = m.metrics()['live']
    assert live['state'] == 'reading' and live['running'] == 1
    assert live['phase'] == 'reading the prompt' and live['prompt_tokens'] == 12
    assert live['generated'] == 0 and live['max_tokens'] == 64
    assert live['elapsed_s'] == 0.0

    clock.advance(4.0)
    m.first_token(row)
    clock.advance(1.0)
    m.step(row, phase='answering', generated=1)
    live = m.metrics()['live']
    assert live['state'] == 'generating' and live['phase'] == 'answering'
    assert live['generated'] == 1 and live['elapsed_s'] == 5.0
    # one token in the one second since it arrived: the window has nothing wider to measure over, so both rates
    # are the mean since the first token (the floor only matters for a younger span)
    assert live['tok_s'] == pytest.approx(1.0) and live['tok_s_mean'] == pytest.approx(1.0)
    assert live['tok_s_window_s'] == RATE_WINDOW_S

    m.finish(row, finish='stop', prompt_tokens=12, reused=2, generated=5)
    after = m.metrics()
    assert after['live']['state'] == 'idle' and 'running' not in after['live']
    assert after['live']['phase'] is None and after['live']['queued'] == 0
    assert m.status_view() == {'busy': False, 'queued': 0}


def test_the_numbers_this_lane_has_no_source_for_stay_null():
    """Nothing on the wire says how far a prompt read got and this lane has no draft counters, so nothing here
    invents either: the read position and the reused prefix stay null until the engine's own per-commit lines name
    them, the prefill rate until a commit gives it a span to divide by, and both draft totals always."""
    m = record()
    m.begin(prompt_tokens=4096, max_new=8)
    live = m.metrics()['live']
    assert live['prompt_read'] is None and live['reused'] is None
    assert live['prefill_tok_s_mean'] is None
    assert live['prompt_total'] == 4096        # this route counted its own prompt; the engine has not said where it is
    assert m.metrics()['engine']['prefill_position'] is False
    assert m.metrics()['engine']['gen'] is None

    run_to_end(m)
    one = m.metrics()['requests'][0]
    assert one['drafts_offered'] is None and one['drafts_accepted'] is None
    totals = m.metrics()['totals']
    assert totals['drafts_offered'] == 0 and totals['drafts_accepted'] == 0
    # and with the run gone there is no live phase at all
    assert m.metrics()['live']['tok_s'] is None


def test_draft_totals_only_sum_reported_runs():
    m = record()
    for offered, accepted in ((None, None), (0, 0), (5, 2), (3, 1)):
        row = m.begin(prompt_tokens=2, max_new=8)
        m.finish(row, finish='stop', prompt_tokens=2, reused=0, generated=3,
                 drafts_offered=offered, drafts_accepted=accepted)
    view = m.metrics()
    assert view['totals']['drafts_offered'] == 8
    assert view['totals']['drafts_accepted'] == 3
    assert [(r['drafts_offered'], r['drafts_accepted']) for r in view['requests']] == [
        (3, 1), (5, 2), (0, 0), (None, None)]


def test_reused_is_null_while_the_run_is_on_the_wire_and_named_when_done_arrives():
    m = record()
    row = m.begin(prompt_tokens=20, max_new=10)
    m.step(row, phase='answering', generated=1)
    assert m.metrics()['live']['reused'] is None
    m.finish(row, finish='length', prompt_tokens=20, reused=7, generated=2)
    assert m.metrics()['requests'][0]['reused'] == 7
    assert m.metrics()['requests'][0]['prompt_read'] == 13       # what the owner did not already hold
    assert m.metrics()['conversation_cache']['reused_tokens'] == 7


def test_queue_view_reports_waiting_and_held_owners_and_its_absence_is_zero():
    without = record()
    assert without.metrics()['live']['queued'] == 0
    assert without.metrics()['engine']['owners_held'] is None
    assert without.v1_status()['concurrency']['owners_held'] is None

    def view():
        return {'waiting': 3, 'worker_busy': True, 'owners': 2, 'owner_limit': 4, 'closed': False}
    m = record(queue_view=view)
    m.begin(prompt_tokens=5, max_new=5)
    assert m.metrics()['live']['queued'] == 3
    assert m.status_view()['queued'] == 3
    assert m.metrics()['engine']['owners_held'] == 2
    assert m.v1_status()['concurrency'] == {'serving': 1, 'requested': 1, 'owners': SLOT_LIMIT, 'owners_held': 2}


# ------------------------------------------------------------------ finished requests

def test_totals_add_every_finished_run_and_the_history_keeps_the_newest_first():
    m = record()
    for index in range(3):
        row = m.begin(prompt_tokens=10, max_new=4, request_id=f'chatcmpl-{index}')
        m.first_token(row)
        m.step(row, phase='answering', generated=2)
        m.finish(row, finish='length', prompt_tokens=10, reused=4, generated=2, prompt_ms=100.0, decode_ms=200.0)
    totals = m.metrics()['totals']
    assert totals['requests'] == 3 and totals['prompt_tokens'] == 30 and totals['reused'] == 12
    assert totals['output_tokens'] == 6 and totals['prompt_ms'] == pytest.approx(300.0)
    assert totals['decode_ms'] == pytest.approx(600.0)
    shown = m.metrics()['requests']
    assert [r['id'] for r in shown] == ['chatcmpl-2', 'chatcmpl-1', 'chatcmpl-0']
    assert shown[0]['finish'] == 'length' and shown[0]['decode_tok_s'] == pytest.approx(10.0)
    assert m.metrics()['requests_kept'] == 3


def test_the_history_is_bounded_and_reports_the_bound():
    m = record(history_keep=3, shown=2)
    for index in range(6):
        row = m.begin(prompt_tokens=1, max_new=1, request_id=f'r{index}')
        m.finish(row, finish='length', prompt_tokens=1, reused=0, generated=1)
    m.metrics()['requests_kept'] == 3
    assert len(m.metrics()['requests']) == 2                      # the shown slice
    assert len(m.metrics(all_requests=True)['requests']) == 3    # ?requests=all
    assert m.metrics()['totals']['requests'] == 6                # every run counted, whatever is kept
    assert [r['id'] for r in m.metrics()['requests']] == ['r5', 'r4']


def test_a_run_the_engine_never_accepted_is_not_a_finished_request():
    m = record()
    row = m.begin(prompt_tokens=100, max_new=8)
    m.abandon(row)
    totals = m.metrics()['totals']
    assert totals['requests'] == 0 and totals['prompt_tokens'] == 0 and totals['refusals'] == 1
    assert m.metrics()['requests'] == []
    assert m.metrics()['live']['state'] == 'idle'
    assert row.get('recorded') is True
    # a second finish on the same row cannot write a second record
    assert m.finish(row, finish='length', generated=1) is None
    assert m.metrics()['totals']['requests'] == 0


def test_a_cancelled_run_is_measured_once_and_named_as_a_cancel():
    m = record()
    row = m.begin(prompt_tokens=9, max_new=32)
    m.first_token(row)
    m.step(row, phase='thinking', generated=3)
    m.finish(row, finish='cancel', generated=3)
    m.finish(row, finish='cancel', generated=3)
    history = m.metrics()['requests']
    assert len(history) == 1 and history[0]['finish'] == 'cancel'
    assert history[0]['reused'] is None and history[0]['prompt_tokens'] == 9 and history[0]['output_tokens'] == 3
    totals = m.metrics()['totals']
    assert totals['cancels'] == 1 and totals['requests'] == 1 and totals['output_tokens'] == 3


def test_tool_markers_the_parser_could_not_use_are_counted_from_the_run():
    m = record()
    row = m.begin(prompt_tokens=4, max_new=8)
    m.finish(row, finish='stop', prompt_tokens=4, reused=0, generated=6, unread=2, args_repaired=1)
    totals = m.metrics()['totals']
    assert totals['tool_calls_unread'] == 2 and totals['tool_args_repaired'] == 1
    assert totals['tool_markup_retries'] == 0            # this lane rewrites no reply
    text = m.prometheus()
    assert 'strata:tool_calls_unread_total 2' in text and 'strata:tool_args_repaired_total 1' in text


# ------------------------------------------------------------------ rates

def test_the_rate_uses_the_recent_window_and_the_floor_serve_uses():
    clock = Clock()
    m = record(clock)
    row = m.begin(prompt_tokens=1000, max_new=1000)
    m.first_token(row)
    for _ in range(10):                                  # 10 tokens in 10 s, one sample per token
        clock.advance(1.0)
        m.step(row, phase='answering', generated=row['generated'] + 1)
    assert m._rate_of(row, clock()) == pytest.approx(1.0)          # the newest window
    assert m._tok_s(clock()) == pytest.approx(1.0)
    assert m._tok_s_mean(clock()) == pytest.approx(10 / 10.0)
    clock.advance(RATE_WINDOW_S * 3)                               # the window runs out: the whole-request mean
    assert m._rate_of(row, clock()) == pytest.approx(10 / 16.0)   # 10 tokens over the 16 s since the first token
    m.finish(row, finish='length', prompt_tokens=1000, reused=0, generated=10)
    assert m._rate_of(row, clock()) == 0.0                        # a finished run has no rate


def test_a_short_run_keeps_its_rate_sample_bound():
    clock = Clock()
    m = record(clock)
    row = m.begin(prompt_tokens=10, max_new=262144)
    m.first_token(row)
    for _ in range(20000):                        # 20 000 tokens in 20 s, sampled at the same moments a real run hits
        clock.advance(0.001)
        m.step(row, phase='answering', generated=row['generated'] + 1)
    assert len(row['rate']) <= 4096
    assert row['generated'] == 20000


# ------------------------------------------------------------------ Prometheus

def test_prometheus_averages_only_what_arrived_between_two_scrapes():
    m = record()
    run_to_end(m, prompt=100, reused=20, tokens=10)
    first = m.prometheus()
    assert 'llamacpp:prompt_tokens_total 80' in first               # read, not held
    assert 'llamacpp:prompt_tokens_cached_total 20' in first
    assert 'llamacpp:tokens_predicted_total 10' in first
    assert 'llamacpp:prompt_seconds_total 2.0' in first
    assert 'llamacpp:prompt_tokens_seconds 40.0' in first          # 80 cells read over the 2 s the run spent on them
    assert 'llamacpp:tokens_predicted_seconds_total 6.0' in first
    assert 'llamacpp:predicted_tokens_seconds 1.6666' in first     # 10 tokens over 6 s of decode
    idle = m.prometheus()                                           # nothing new happened
    assert 'llamacpp:prompt_tokens_seconds 0' in idle and 'llamacpp:predicted_tokens_seconds 0' in idle
    assert 'llamacpp:requests_processing 0' in idle and 'llamacpp:requests_deferred 0' in idle
    assert 'llamacpp:tokens_predicted_total 10' in idle            # the counter itself keeps its total
    run_to_end(m, prompt=50, reused=0, tokens=5)
    second = m.prometheus()
    assert 'llamacpp:prompt_tokens_total 130' in second and 'llamacpp:tokens_predicted_total 15' in second


def test_metrics_text_format_reuses_vllm_names_and_omits_what_this_lane_cannot_report():
    from serve import prometheus
    m = record(queue_view=lambda: {'waiting': 1, 'owners': 2})
    run_to_end(m)
    text = prometheus.render(m.metrics(), m.latencies())
    assert text.startswith('# HELP vllm:num_requests_running')
    for name in ('vllm:num_requests_waiting', 'vllm:kv_cache_usage_perc', 'vllm:prompt_tokens_total',
                 'vllm:generation_tokens_total', 'vllm:prefix_cache_hits_total', 'vllm:num_preemptions_total',
                 'vllm:time_to_first_token_seconds_bucket', 'vllm:e2e_request_latency_seconds_count',
                 'strata:live_state', 'strata:totals_decode_seconds_total', 'strata:engine_max_context'):
        assert name in text, name
    assert 'model_name="test-model"' in text
    # an expert-cache hit rate and per-card memory are not measured here, so no sample claims them
    assert 'strata:last_hit_rate' not in text and 'strata:gpu_util' not in text
    assert 'strata:conversation_cache' not in m.prometheus()       # this lane has no cache log to poll
    assert prometheus.wants_prometheus('text/plain', '') and prometheus.wants_prometheus('', 'format=prometheus')
    assert not prometheus.wants_prometheus('application/json', '')


# ------------------------------------------------------------------ slots

def test_slots_name_the_owner_on_each_of_the_four_and_which_one_is_running():
    held = {0: {'held': True, 'generation': 7, 'committed_cells': 300},
            1: {'held': True, 'generation': 2, 'committed_cells': None}}
    m = record(slot_view=lambda: held, queue_view=lambda: {'waiting': 0, 'owners': 2})
    idle = m.slots()
    assert [row['slot'] for row in m.slot_rows()] == [0, 1, 2, 3]
    assert [row['state'] for row in idle] == ['idle'] * 4
    assert idle[0]['held'] is True and idle[0]['generation'] == 7 and idle[0]['n_prompt_tokens'] == 300
    assert idle[1]['held'] is True and idle[1]['n_prompt_tokens'] == 0   # accepted, nothing recorded yet
    assert idle[2]['held'] is False and idle[2]['generation'] is None
    # the same four rows under the names strata_cli reads: prompt_tokens, not n_prompt_tokens
    assert [r['prompt_tokens'] for r in m.slot_rows()] == [300, 0, 0, 0]
    assert [r['held_tokens'] for r in m.slot_rows()] == [300, 0, 0, 0]
    assert all('n_ctx' not in r for r in m.slot_rows())
    assert all(row['n_ctx'] == 262144 for row in idle)

    row = m.begin(prompt_tokens=40, max_new=8)
    row['slot'] = 1
    m.first_token(row)
    m._clock.advance(3.0)
    m.step(row, phase='answering', generated=3)
    live_slots = m.metrics()['live']['slots']
    assert [r['state'] for r in live_slots] == ['idle', 'generating', 'idle', 'idle']
    assert live_slots[1]['prompt_tokens'] == 40 and live_slots[1]['generated'] == 3
    assert live_slots[1]['request_id'] is None                 # the run had no id yet
    assert live_slots[1]['elapsed_s'] == 3.0 and live_slots[1]['tok_s'] == pytest.approx(1.0)
    assert live_slots[1]['prompt_read'] is None                # the wire reports no position
    assert live_slots[0]['request_id'] is None and live_slots[0]['tok_s'] is None
    assert m.slots()[1]['is_processing'] is True and m.slots()[1]['n_prompt_tokens'] == 40
    m.finish(row, finish='length', prompt_tokens=40, reused=0, generated=3)
    assert [r['state'] for r in m.slot_rows()] == ['idle'] * 4


def test_a_slot_view_that_names_no_slot_is_left_out_rather_than_guessed():
    # the host stand-in's leases are plain integers: no slot, no generation, nothing to report
    m = record(slot_view=lambda: {}, queue_view=lambda: {'waiting': 0, 'owners': 4})
    rows = m.slot_rows()
    assert [r['held'] for r in rows] == [False] * 4
    assert [r['generation'] for r in rows] == [None] * 4
    assert m.metrics()['engine']['owners_held'] == 4


# ------------------------------------------------------------------ the read routes' shapes

def test_props_models_and_health_report_only_what_this_route_knows():
    from server_parts.orin_shared_wire import SAMPLING_DEFAULTS
    m = record(family='qwen4', chat_template='hello {{ . }}', chat_template_caps={'tools': True})
    m.api_key = True
    props = m.props()
    params = props['default_generation_settings']['params']
    assert params['temperature'] == SAMPLING_DEFAULTS['temperature']
    assert params['repeat_penalty'] == SAMPLING_DEFAULTS['penalty_repeat']
    assert params['n_predict'] == m.output_cap
    assert props['total_slots'] == SLOT_LIMIT and props['model_alias'] == 'test-model'
    assert props['chat_template'] == 'hello {{ . }}' and props['chat_template_caps'] == {'tools': True}
    assert props['models_autoload'] is False and props['is_sleeping'] is False     # no restart, and it is loaded
    assert 'build_info' not in props                                              # the wire carries no engine version
    assert m.props('other-model') is None

    model = m.models()[0]
    assert model['limit'] == {'context': 262144, 'output': 262144}
    assert model['max_model_len'] == 262144 and model['meta']['llamaswap']['max_output_tokens'] == 262144
    assert model['architecture']['input_modalities'] == ['text']
    assert m.models()[0]['status'] == {'value': 'loaded'}

    health = m.health()
    assert health == {'status': 'ok', 'max_context': 262144, 'model': 'test-model', 'family': 'qwen4',
                      'images': False, 'api_key': True, 'image_generation': False, 'loaded': True,
                      'service': 'strata'}

    no_template = record()
    assert 'chat_template' not in no_template.props()
    assert no_template.health()['family'] is None and no_template.health()['api_key'] is False
    assert no_template.models()[0]['status'] == {'value': 'loaded'}
    assert OrinMetrics(model='m', context=1, output_cap=1, ready=lambda: False).models()[0]['status'] == \
        {'value': 'unloaded'}


def test_status_view_gives_the_clock_fields_as_elapsed_and_drops_the_clock():
    clock = Clock()
    m = record(clock)
    row = m.begin(prompt_tokens=10, max_new=10)
    clock.advance(3.0)
    m.first_token(row)
    clock.advance(2.0)
    m.step(row, phase='thinking', generated=4)
    s = m.status_view()
    assert s['busy'] is True and s['elapsed_s'] == 5.0 and s['phase'] == 'thinking' and s['generated'] == 4
    # 4 tokens over the 2 s since the first token, and no wider window to measure them over
    assert s['tokens_per_s'] == pytest.approx(2.0) and s['tokens_per_s_mean'] == pytest.approx(2.0)
    assert 'started' not in s and 'first_token' not in s
    assert m.metrics()['live']['elapsed_s'] == 5.0


def test_v1_status_and_the_telemetry_contract_say_one_run_at_a_time_and_four_owners():
    m = record(queue_view=lambda: {'waiting': 2, 'owners': 1})
    run_to_end(m)
    status = m.v1_status()
    assert status['service'] == 'strata' and status['model'] == 'test-model' and status['loaded'] is True
    assert status['auto_load'] is False                       # a shared engine that exits is not restarted
    assert status['concurrency'] == {'serving': 1, 'requested': 1, 'owners': 4, 'owners_held': 1}
    assert status['dialects'] == ['/v1/chat/completions', '/v1/messages', '/v1/responses']
    assert status['structured_output'] == {'formats': ['json_object', 'json_schema'], 'method': 'prompt_and_validate',
                                           'constrained_decoding': False, 'stream_buffered': True,
                                           'schema_validation': 'jsonschema_if_available_else_object_only'}
    assert status['vram'] == {'elastic': False}              # preallocated at start, never grown
    assert status['activity']['requests'] == 1 and status['activity']['in_flight'] == 2   # 0 running + 2 waiting
    assert status['last_timings']['predicted_n'] == 4
    assert status['machine']['gpu'] is None and status['machine']['ram'] is None   # no sampler asked for

    from strata_cli.client import normalize_legacy
    snapshot = normalize_legacy(m.metrics(), status)
    assert snapshot['schema_version'] == 1 and snapshot['work']['slots_effective'] == 1


def test_telemetry_view_is_the_normalized_contract_with_this_lane_named():
    m = record(queue_view=lambda: {'waiting': 0, 'owners': 0})
    snapshot = m.telemetry_view()
    assert snapshot['source'] == 'orin-shared-v1'
    assert snapshot['work']['slots_requested'] == SLOT_LIMIT
    assert snapshot['work']['max_queue'] is None
    assert snapshot['model']['id'] == 'test-model' and snapshot['model']['context'] == 262144
    assert snapshot['rates']['prefill_tok_s'] is None


def test_the_machine_sampler_is_off_until_it_is_asked_and_stops_when_asked_to():
    plain = record()
    assert plain.hardware() == {'now': {}, 'history': {}, 'static': {}}
    assert plain.metrics()['hardware'] == {} and plain.metrics()['hardware_static'] == {}
    plain.close()                                             # nothing to stop, and closing is safe

    asked = record(telemetry=True)
    first = asked.hardware()
    assert set(first) == {'now', 'history', 'static'}
    assert asked._telemetry is not None and asked.telemetry_on is True
    asked.close()
    assert asked._telemetry is None
    asked.close()                                            # idempotent


# ------------------------------------------------------------------ what it keeps

def test_the_record_holds_no_prompt_reply_or_key():
    """Nothing a request brought - its text, its tool arguments, a key - is kept in anything these routes answer."""
    names = {'length', 'stop', 'cancel', 'reading the prompt', 'thinking', 'answering', 'test-model', 'strata',
             'qwen4', 'chatcmpl-one', 'none', 'orin-shared-v1', 'idle', 'reading', 'generating', 'ok',
             'unavailable', '/v1/chat/completions', '/v1/messages', '/v1/responses', 'json_object', 'json_schema',
             'prompt_and_validate', 'jsonschema_if_available_else_object_only'}
    m = record(queue_view=lambda: {'waiting': 0, 'owners': 1},
               slot_view=lambda: {3: {'held': True, 'generation': 1, 'committed_cells': 12}})
    row = m.begin(prompt_tokens=6, max_new=4, request_id='chatcmpl-one')
    m.first_token(row)
    m.step(row, phase='thinking', generated=1)
    m.finish(row, finish='stop', prompt_tokens=6, reused=2, generated=3, reasoning_tokens=1,
             timings={'prompt_ms': 10.0, 'decode_ms': 20.0, 'predicted_n': 3})

    def strings(node, out):
        if isinstance(node, dict):
            for sub in node.values():
                strings(sub, out)
        elif isinstance(node, (list, tuple)):
            for sub in node:
                strings(sub, out)
        elif isinstance(node, str):
            out.add(node)

    blobs = [m.metrics(all_requests=True), m.v1_status(), m.status_view(), m.slots(), m.slot_rows(),
             m.telemetry_view(), m.health(), m.props()]
    found = set()
    for blob in blobs:
        strings(blob, found)
    assert found <= names, sorted(found - names)
    # the text formats carry names and numbers, and the only value they carry from a request is its id
    import re
    text = m.prometheus() + prometheus_text(m)
    labels = set(re.findall(r'([a-z_]+)="([^"]*)"', text))
    assert {key for key, _ in labels} <= {'model_name', 'le', 'state', 'gpu'}
    assert {value for _, value in labels} <= {'test-model', '+Inf'} | {str(b) for b in
                                                          __import__('serve.prometheus', fromlist=['BUCKETS']).BUCKETS} \
        | {'idle', 'reading', 'generating', 'unloaded'}
    assert json.dumps(blobs, sort_keys=True).count('chatcmpl-one') == 2      # the id, and only the id


def prometheus_text(m):
    from serve import prometheus
    return prometheus.render(m.metrics(), m.latencies())


# ------------------------------------------------- the engine's per-commit lines as the reading position

COMMIT = 'slot={} generation={} old_cells={} cells={}'


def test_a_prefill_commit_names_where_the_read_got_to_and_starts_the_clock():
    m = record()
    row = m.begin(prompt_tokens=3000, max_new=100)
    row['slot'] = 1
    assert m.prefill_commit(slot=1, generation=7, old_cells=500, cells=1524) is True
    live = m.metrics()['live']
    assert live['state'] == 'reading' and live['prompt_read'] == 1524 and live['prompt_total'] == 3000
    # the cells this owner already held at the first commit are the reused prefix S_DONE reports at the end
    assert live['reused'] == 500 and live['prefill_tok_s_mean'] is None      # one commit: no span to divide by
    assert m.metrics()['engine']['prefill_position'] is True
    assert m.prompt_progress(row) == (1524, 3000)

    m._clock.advance(2.0)
    assert m.prefill_commit(slot=1, generation=7, old_cells=1524, cells=2548) is True
    live = m.metrics()['live']
    assert live['prompt_read'] == 2548 and live['reused'] == 500
    # 1,024 cells read in the 2 s since the first commit, and 2,048 in the 2 s since the run was taken
    assert live['prefill_tok_s_mean'] == pytest.approx(1024 / 2.0)

    m.first_token(row)
    m.finish(row, finish='stop', prompt_tokens=3000, reused=500, generated=3, prompt_ms=900.0, decode_ms=300.0)
    one = m.metrics()['requests'][0]
    # what the commits measured survives the run; the position the engine named beats the arithmetic from DONE
    assert one['prompt_read'] == 2548 and one['prompt_total'] == 3000 and one['reused'] == 500
    assert one['prefill_tok_s_mean'] == pytest.approx(512.0)


def test_a_commit_for_a_different_owner_a_moved_generation_or_a_finished_run_is_dropped():
    def slots():
        return {1: {'held': True, 'generation': 7, 'committed_cells': 300}}
    m = record(slot_view=slots)
    row = m.begin(prompt_tokens=2000, max_new=8)
    row['slot'] = 1
    # this lane holds four owners at once: a frame for another slot cannot describe this run's prompt
    assert m.prefill_commit(slot=2, generation=7, old_cells=0, cells=1024) is False
    # and the generation this run holds moved on, so the line is not about the cells this run is filling
    assert m.prefill_commit(slot=1, generation=8, old_cells=0, cells=1024) is False
    assert m.metrics()['live']['prompt_read'] is None and m.metrics()['engine']['prefill_position'] is False
    # a run whose slot this route does not know still takes the commit, as long as it is the only one reading
    other = record()
    r2 = other.begin(prompt_tokens=2000, max_new=8)
    assert other.prefill_commit(slot=3, generation=4, old_cells=0, cells=100) is True
    assert other.metrics()['live']['prompt_read'] == 100
    # numbers that do not add up, in either order: a commit that adds no cell, or walks the read backwards
    assert other.prefill_commit(slot=3, generation=4, old_cells=100, cells=100) is False
    assert other.prefill_commit(slot=3, generation=4, old_cells=100, cells=99) is False
    assert other.prefill_commit(slot=3, generation=4, old_cells=100, cells=-5) is False
    assert other.prefill_commit(slot=3, generation=4, old_cells=None, cells=200) is False
    assert other.prefill_commit(slot=3, generation=4, old_cells=200, cells=10 ** 12) is False   # past an owner's cap
    assert other.metrics()['live']['prompt_read'] == 100                                        # nothing changed
    # once the run is answering, its prompt read is over: a commit after it is someone else's business
    other.first_token(r2)
    assert other.prefill_commit(slot=3, generation=4, old_cells=100, cells=400) is False
    other.finish(r2, finish='stop', prompt_tokens=2000, reused=0, generated=2, prompt_ms=100.0, decode_ms=100.0)
    assert other.prefill_commit(slot=3, generation=4, old_cells=0, cells=100) is False         # nothing is reading


def test_the_prompt_total_the_route_counted_is_what_a_commit_is_measured_against():
    # A lease re-sends the whole conversation, so the engine reads more cells than the request rendered: the record
    # is told the real number, and a commit that runs past it is reported as the whole prompt, not past it.
    m = record()
    row = m.begin(prompt_tokens=613, max_new=64)
    m.note_prompt_total(row, 3000)
    assert m.metrics()['live']['prompt_total'] == 3000
    assert m.prefill_commit(slot=0, generation=1, old_cells=0, cells=4096) is True
    assert m.prompt_progress(row) == (3000, 3000)
    m.note_prompt_total(row, 1)                        # mid-read, a smaller total would read as "1 of 1"
    assert m.metrics()['live']['prompt_total'] == 3000


def test_the_answer_rate_follows_serives_rule_for_the_decode_span():
    # server.py:7101-7102: the rate is tokens after the first, over the span between the first and the last, so a
    # one-token answer has no span and reports no rate at all.
    m = record()
    one = m.begin(prompt_tokens=100, max_new=16)
    m.first_token(one)
    m.step(one, phase='answering', generated=1)
    m.finish(one, finish='stop', prompt_tokens=100, reused=0, generated=1, prompt_ms=40.0, decode_ms=12.0)
    row = m.metrics()['requests'][0]
    assert row['decode_ms'] == 12.0 and row['decode_tok_s'] is None

    two = m.begin(prompt_tokens=100, max_new=16)
    m.first_token(two)
    m.step(two, phase='answering', generated=24)
    m.finish(two, finish='length', prompt_tokens=100, reused=0, generated=24, prompt_ms=900.0, decode_ms=1200.0,
             timings={'prompt_ms': 900.0, 'predicted_ms': 1200.0, 'predicted_n': 24})
    row = m.metrics()['requests'][0]
    assert row['decode_ms'] == 1200.0 and row['decode_tok_s'] == 20.0
    totals = m.metrics()['totals']
    assert totals['decode_ms'] == 1212.0 and totals['prompt_ms'] == 940.0
    # the counter llama.cpp's dashboard reads was 0.0 while this route mislaid the span
    assert 'llamacpp:tokens_predicted_seconds_total 1.212' in m.prometheus()
    assert m.v1_status()['last_timings']['predicted_ms'] == 1200.0


def test_slot_rows_exposes_prefill_telemetry_only_while_reading():
    t = [100.0]
    m = OrinMetrics(clock=lambda: t[0])
    row = m.begin('req-prefill', prompt_tokens=2048, max_new=64)
    m.bind_slot(row, slot=1, generation=7)

    # Reading before any prefill rate is measured: prompt_total set, prefill_tok_s_mean stays None
    s1 = m.slot_rows()[1]
    assert s1['state'] == 'reading'
    assert s1['prompt_total'] == 2048
    assert s1['prefill_tok_s_mean'] is None
    assert m.slot_rows()[0]['prompt_total'] is None
    assert m.slot_rows()[0]['prefill_tok_s_mean'] is None

    # First commit anchors, second commit measures 512 tok/s
    m.prefill_commit(slot=1, generation=7, old_cells=0, cells=512)
    t[0] = 101.0
    m.prefill_commit(slot=1, generation=7, old_cells=512, cells=1024)
    s1 = m.slot_rows()[1]
    assert s1['state'] == 'reading'
    assert s1['prompt_read'] == 1024
    assert s1['prompt_total'] == 2048
    assert s1['prefill_tok_s_mean'] == 512.0

    # Once generating, per-slot prefill fields return to None while decode tok_s works
    t[0] = 102.0
    m.note_token(row, 1)
    t[0] = 103.0
    m.note_token(row, 10)
    s1 = m.slot_rows()[1]
    assert s1['state'] == 'generating'
    assert s1['prompt_total'] is None
    assert s1['prefill_tok_s_mean'] is None
    assert s1['tok_s'] is not None
