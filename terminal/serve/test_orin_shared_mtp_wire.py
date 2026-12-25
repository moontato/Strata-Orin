"""Protocol/lifecycle tests for the sampled-MTP wire client using a loopback child."""
import json
import os
import subprocess
import sys
import threading
import time
import unittest
from http.server import ThreadingHTTPServer
from urllib.request import Request as HttpRequest, urlopen

from server_parts.orin_shared_http import create_handler
from server_parts.orin_shared_lifecycle import Lifecycle
from server_parts.orin_shared_mtp_wire import Client


_FAKE_ENGINE = r'''
import sys, time
owners = {}
generations = [0, 0, 0, 0]
active = {}
prefilled = False
def emit(line):
    print(line, flush=True)
emit('S_READY 2 4 1048576 262144')
for line in sys.stdin:
    fields = line.rstrip('\n').split(' ')
    if fields[0] == 'S_NEW':
        slot = int(fields[1]); generations[slot] += 1
        owners[slot] = generations[slot]
        emit(f'S_NEW {slot} {generations[slot]}')
    elif fields[0] == 'S_BATCH':
        count = int(fields[1]); clauses = fields[2:]
        active.clear(); accepted = []; prefilled = False
        for clause in clauses:
            f = clause.split(':', 13)
            slot, gen, maximum = int(f[0]), int(f[1]), int(f[2])
            prompt = f[13].split(',')
            active[slot] = [gen, maximum, len(prompt), 0]
            accepted.append(f'{slot}:{gen}:{len(prompt)}:0')
        emit('S_ACCEPT_BATCH ' + str(count) + ' ' + ' '.join(accepted))
        emit('S_POLL_BATCH')
    elif fields[0] == 'S_NEXT_BATCH':
        time.sleep(0.01)
        if not prefilled:
            # The engine fills every accepted prompt as its own unit, reports it, and polls before the first wave.
            prefilled = True
            emit('S_PREFILLED_BATCH')
            emit('S_POLL_BATCH')
            continue
        for slot in list(sorted(active)):
            gen, maximum, prompt, produced = active[slot]
            produced += 1
            active[slot][3] = produced
            emit(f'S_T {slot} {gen} {20 + slot}')
            if produced == maximum:
                emit(f'S_DONE {slot} {gen} {prompt} 0 {produced} {prompt + produced}')
                del active[slot]
        if active:
            emit('S_POLL_BATCH')
    elif fields[0] == 'S_CANCEL':
        slot, gen = int(fields[1]), int(fields[2])
        active.pop(slot, None)
        emit(f'S_CANCELLED {slot} {gen}')
        if active:
            emit('S_POLL_BATCH')
    elif fields[0] == 'S_DROP':
        slot, gen = int(fields[1]), int(fields[2])
        owners.pop(slot, None)
        emit(f'S_DROP {slot} {gen}')
    elif fields[0] == 'S_QUIT':
        emit('S_BYE')
        break
    else:
        raise RuntimeError('unexpected frame: ' + line)
'''


def _client():
    process = subprocess.Popen([sys.executable, '-u', '-c', _FAKE_ENGINE], stdin=subprocess.PIPE,
                               stdout=subprocess.PIPE, stderr=subprocess.DEVNULL)
    client = Client(process, vocab_size=128)
    client.ready(3)
    return client


class _StubPipe:
    def __init__(self, fd):
        self._fd = fd

    def fileno(self):
        return self._fd

    def close(self):
        try:
            os.close(self._fd)
        except OSError:
            pass


class _StubProcess:
    """A child that is still releasing its device memory when both reap bounds expire (no real process needed)."""

    def __init__(self):
        read_fd, write_fd = os.pipe()
        self.stdin, self.stdout = _StubPipe(write_fd), _StubPipe(read_fd)
        self.kills = 0
        self.waits = []
        self.returncode = None

    def kill(self):
        self.kills += 1

    def poll(self):
        return None

    def wait(self, timeout=None):
        self.waits.append(timeout)
        raise subprocess.TimeoutExpired('stub engine', timeout)


class SampledMtpWireTests(unittest.TestCase):
    def test_multi_owner_batch_roundtrip(self):
        client = _client()
        leases = [client.new(3), client.new(3)]
        cursors = client.run_batch([
            {'lease': leases[0], 'prompt': [1, 2], 'max_new': 2,
             'sampling': {'seed': 11, 'temperature': 0.7, 'top_p': 0.9}},
            {'lease': leases[1], 'prompt': [3], 'max_new': 1,
             'sampling': {'seed': 12, 'temperature': 0.0}},
        ], 3)
        for lease, cursor, expected in ((leases[0], cursors[leases[0]], 2), (leases[1], cursors[leases[1]], 1)):
            event = cursor.event(3)
            self.assertEqual(event.kind, 'poll')
            event = cursor.respond('next', 3)
            tokens = []
            while event.kind != 'done':
                self.assertEqual(event.kind, 'token')
                tokens.append(event.token)
                event = cursor.respond('next', 3)
            self.assertEqual(tokens, [20 + lease._slot] * expected)
            self.assertEqual(event.generated, expected)
            self.assertEqual(event.occupied, event.prompt + expected)
        for lease in leases:
            client.drop(lease, 3)
        client.quit(3)

    def test_lifecycle_batches_ephemeral_requests_and_drops_them(self):
        client = _client()
        lifecycle = Lifecycle(client, queue_limit=4, io_timeout=3)
        results = lifecycle.run_batch([
            {'prompt': [1, 2], 'max_new': 2, 'sampling': {'seed': 4}},
            {'prompt': [3], 'max_new': 1, 'sampling': {'seed': 5}},
        ], timeout=3)
        self.assertEqual([result['tokens'] for result in results], [[20, 20], [21]])
        self.assertEqual([result['generated'] for result in results], [2, 1])
        lifecycle.close()

    def test_batch_cancellation_retires_only_the_cancelled_lease(self):
        client = _client()
        lifecycle = Lifecycle(client, queue_limit=4, io_timeout=3)
        lease = lifecycle.create(timeout=3)
        cancel = threading.Event()
        timer = threading.Timer(0.06, cancel.set)
        timer.start()
        with self.assertRaises(TimeoutError):
            lifecycle.run_batch([{'lease': lease, 'prompt': [1], 'max_new': 100}], timeout=3, cancel=cancel)
        timer.join()
        self.assertTrue(lifecycle.available())
        with self.assertRaises(ValueError):
            lifecycle.drop(lease, timeout=3)
        replacement = lifecycle.create(timeout=3)
        lifecycle.drop(replacement, timeout=3)
        lifecycle.close()

    def test_close_reports_a_child_still_releasing_memory_instead_of_raising(self):
        # A fail-stopped engine spends real time releasing the device memory it registered.  close() must report that
        # on the client rather than raise, so it cannot replace the error the run is already reporting.
        process = _StubProcess()
        client = Client(process, vocab_size=128)
        client.close()                       # must not raise TimeoutExpired
        self.assertFalse(client._reaped)
        self.assertEqual(process.kills, 2)   # killed, waited, killed again, then reported

    def test_close_reaps_a_child_that_quit_cleanly(self):
        client = _client()
        client.quit(3)                       # S_QUIT / S_BYE: the child exits on its own
        client.close()
        self.assertTrue(client._reaped)
        self.assertEqual(client._process.returncode, 0)

    def test_close_kills_a_child_that_is_still_running_and_still_reaps_it(self):
        client = _client()                   # ready, never asked to quit: close() has to reap it
        client.close()
        self.assertTrue(client._reaped)
        self.assertNotEqual(client._process.returncode, 0)

    def test_http_batch_endpoint_returns_owner_local_choices(self):
        class FakeLifecycle:
            def run_batch(self, requests, *, timeout, cancel):
                results = []
                for index, item in enumerate(requests):
                    tokens = [65, 66] if index == 0 else [67]
                    results.append({'lease': None, 'epoch': None, 'prompt': len(item['prompt']), 'reused': 0,
                                    'generated': len(tokens), 'occupied': len(item['prompt']) + len(tokens),
                                    'tokens': tokens, 'submitted_prompt': list(item['prompt'])})
                return results

            def available(self):
                return True

        handler = create_handler(FakeLifecycle(), model='local', render_prompt=lambda messages: [len(messages)],
                                 token_bytes=lambda token: bytes((token,)), ready=lambda: True)
        server = ThreadingHTTPServer(('127.0.0.1', 0), handler)
        thread = threading.Thread(target=server.serve_forever, daemon=True)
        thread.start()
        try:
            body = {'model': 'local', 'requests': [
                {'messages': [{'role': 'user', 'content': 'one'}], 'max_tokens': 2},
                {'messages': [{'role': 'user', 'content': 'two'}], 'max_tokens': 1, 'temperature': 0.5},
            ]}
            request = HttpRequest(f'http://127.0.0.1:{server.server_address[1]}/v1/orin/batch',
                                  data=json.dumps(body).encode(), headers={'Content-Type': 'application/json'})
            with urlopen(request, timeout=3) as response:
                result = json.loads(response.read())
            self.assertEqual([choice['message']['content'] for choice in result['choices']], ['AB', 'C'])
            self.assertEqual([choice['finish_reason'] for choice in result['choices']], ['length', 'length'])
            self.assertEqual(result['usage']['completion_tokens'], 3)
        finally:
            server.shutdown()
            server.server_close()
            thread.join()

    def test_prefill_completion_frame_is_part_of_the_batch_protocol(self):
        # The batch pump reports S_PREFILLED_BATCH once every accepted prompt is in the ledger, before the poll that
        # follows it.  A driver that treated it as an unknown frame closed the wire and fail-stopped the engine at
        # the first transaction, with no verifier row ever run.
        client = _client()
        lease = client.new(3)
        cursors = client.run_batch([{'lease': lease, 'prompt': [1, 2, 3], 'max_new': 2,
                                     'sampling': {'seed': 7, 'temperature': 0.8}}], 3)
        cursor = cursors[lease]
        event, tokens = cursor.event(3), []
        while event.kind != 'done':
            if event.kind == 'token':
                tokens.append(event.token)
            event = cursor.respond('next', 3)
        self.assertEqual(tokens, [20 + lease._slot] * 2)
        self.assertEqual(client.prefill_completions, 1)
        client.drop(lease, 3)
        client.quit(3)

    def test_a_frame_outside_the_batch_protocol_still_fails_closed(self):
        # Only S_PREFILLED_BATCH is the frame the driver may not know: any other unknown frame still stops the lane and
        # reaches the owner as a failure rather than a timeout.
        engine = _FAKE_ENGINE.replace("emit('S_PREFILLED_BATCH')", "emit('S_WAT')")
        process = subprocess.Popen([sys.executable, '-u', '-c', engine], stdin=subprocess.PIPE,
                                   stdout=subprocess.PIPE, stderr=subprocess.DEVNULL)
        client = Client(process, vocab_size=128)
        client.ready(3)
        lease = client.new(3)
        cursors = client.run_batch([{'lease': lease, 'prompt': [1], 'max_new': 2,
                                     'sampling': {'seed': 7, 'temperature': 0.8}}], 3)
        raised = False
        try:
            for _ in range(10):
                if cursors[lease].event(3).kind == 'done':
                    break
        except RuntimeError:
            raised = True
        self.assertTrue(raised, 'an unknown frame must reach the owner as a failure')
        self.assertEqual(client.prefill_completions, 0)
        client.close()

    def test_close_records_the_reap_bound_it_used(self):
        process = _StubProcess()
        client = Client(process, vocab_size=128)
        client.close()
        self.assertFalse(client._reaped)
        # close() asked for two one-second bounds and reported the miss instead of raising.
        self.assertEqual(process.waits, [1, 1])
        self.assertGreaterEqual(client.reap_seconds, 0.0)


if __name__ == '__main__':
    unittest.main()
