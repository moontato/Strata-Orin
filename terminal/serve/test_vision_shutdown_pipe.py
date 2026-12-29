"""Encoder pipe teardown is best-effort after the child exits during service shutdown."""
from __future__ import annotations

import shutil
import tempfile
import threading
import unittest
from pathlib import Path

from serve.server import Vision


class ClosingPipe:
    def __init__(self, fail_close: bool = False):
        self.fail_close = fail_close
        self.closed = False
        self.writes: list[str] = []

    def write(self, text: str) -> None:
        self.writes.append(text)

    def flush(self) -> None:
        pass

    def close(self) -> None:
        self.closed = True
        if self.fail_close:
            raise BrokenPipeError(32, "pipe closed by child")


class EncoderProcess:
    def __init__(self, *, broken: bool):
        self.stdin = ClosingPipe(fail_close=broken)
        self.stdout = ClosingPipe(fail_close=broken)
        self.waited = False
        self.killed = False

    def wait(self, timeout: float) -> int:
        self.waited = True
        return 0

    def kill(self) -> None:
        self.killed = True


class VisionShutdownPipe(unittest.TestCase):
    def make_vision(self, proc) -> tuple[Vision, Path]:
        root = Path(tempfile.mkdtemp(prefix="strata-vision-shutdown-"))
        self.addCleanup(shutil.rmtree, root, True)
        (root / "image.sve").write_bytes(b"rows")
        vision = Vision.__new__(Vision)
        vision.proc = proc
        vision.lock = threading.RLock()
        vision.stopped = False
        vision.dir = root
        return vision, root

    def test_broken_pipe_while_closing_does_not_fail_shutdown(self):
        proc = EncoderProcess(broken=True)
        vision, root = self.make_vision(proc)

        vision.shutdown()

        self.assertTrue(proc.waited)
        self.assertEqual(proc.stdin.writes, ["QUIT\n"])
        self.assertFalse(proc.killed)
        self.assertTrue(proc.stdin.closed and proc.stdout.closed)
        self.assertTrue(vision.stopped)
        self.assertFalse(root.exists(), "shutdown should still remove the encoder's temporary directory")

    def test_shutdown_before_a_lazy_encoder_starts_is_clean(self):
        vision, root = self.make_vision(None)

        vision.shutdown()

        self.assertTrue(vision.stopped)
        self.assertFalse(root.exists())


if __name__ == "__main__":
    unittest.main()
