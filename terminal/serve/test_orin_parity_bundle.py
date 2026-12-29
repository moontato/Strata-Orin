"""Host-only checks for shared serving request parity."""
import pytest

from serve.server_parts.orin_shared_http import serial_sampling, _unsupported_chat_fields
from serve.server_parts.orin_shared_reasoning import budget_of, reasoning


def test_sampling_penalty_zero_and_repeat_alias():
    for body in ({'repeat_penalty': 1.1, 'penalty_last_n': 0},
                 {'repeat_penalty': 1.1}):
        cfg, bad = serial_sampling(body, lane_open=True)
        assert not bad and cfg['penalty_last_n'] == 64
    for body in ({'repeat_penalty': 1.1, 'repeat_last_n': 9},
                 {'options': {'repeat_penalty': 1.1, 'repeat_last_n': 9}}):
        assert not _unsupported_chat_fields(body)
        assert serial_sampling(body, lane_open=True)[0]['penalty_last_n'] == 9
    assert serial_sampling({'repeat_penalty': 1.1, 'repeat_last_n': 9, 'penalty_last_n': 3}, lane_open=True)[0]['penalty_last_n'] == 3
    for alias in (0, -1, False, '9'):
        assert serial_sampling({'repeat_penalty': 1.1, 'repeat_last_n': alias}, lane_open=True)[0]['penalty_last_n'] == 64
    assert serial_sampling({'penalty_last_n': 0}, lane_open=True) == (None, set())


def test_sampled_zero_seed(monkeypatch):
    monkeypatch.setattr('serve.server_parts.orin_shared_http.secrets.randbits', lambda n: 0)
    assert serial_sampling({'temperature': 0.7, 'seed': 0}, lane_open=True)[0]['seed'] == 1
    assert serial_sampling({'temperature': 0, 'repeat_penalty': 1.1, 'seed': 0}, lane_open=True)[0]['seed'] == 0


def test_budget_precedence_and_zero():
    assert budget_of({'thinking_budget': 8, 'thinking_token_budget': 5}) == 5
    assert budget_of({'reasoning_budget_tokens': None, 'thinking_token_budget': 5.0}) == 5
    assert budget_of({'thinking_budget': -1}) is None
    assert budget_of({'thinking_budget': 0}) is None
    assert reasoning(None, 0, default=True) == (True, None)
    assert reasoning(None, 0, default=False) == (False, None)
    with pytest.raises(ValueError):
        budget_of({'thinking_budget': True})
    with pytest.raises(ValueError):
        budget_of({'thinking_budget': 1.5})
