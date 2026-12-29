"""Reasoning controls for the Orin shared-KV HTTP routes."""
from serve.qwen4_dialect import EFFORT

BUDGET_FIELDS = ('reasoning_budget_tokens', 'thinking_token_budget', 'thinking_budget', 'thinking_budget_tokens')


def budget_of(body, thinking=None):
    """Use the first non-null alias, then the nested budget, as upstream does."""
    values = [body.get(name) for name in BUDGET_FIELDS]
    if isinstance(thinking, dict):
        values.append(thinking.get('budget_tokens'))
    value = next((v for v in values if v is not None), None)
    if value is None:
        return None
    if type(value) is float and value.is_integer():
        value = int(value)
    if type(value) is not int:
        raise ValueError('reasoning budget must be a whole number')
    return value if value > 0 else None


def reasoning(effort, budget, default=False):
    """Return (thinking enabled, Qwen4 effort), with explicit effort ahead of a budget hint."""
    if effort is not None and effort != 'default':
        if not isinstance(effort, str) or effort not in EFFORT:
            raise ValueError('invalid reasoning effort')
        level = EFFORT[effort]
        return level is not None, level
    if effort == 'default':
        return True, None
    if budget is not None and budget > 0:
        # The budget steers the native effort tier and, when supported, triggers a decode-time wrap-up.
        return True, 'low' if budget <= 2048 else 'high' if budget <= 16384 else 'xhigh'
    return bool(default), None


def require_continuation_support(lifecycle, thinking, budget, encoder):
    """The asynchronous sampled-MTP batch cursor cannot finish at a token fence."""
    if thinking and type(budget) is int and budget > 0 and callable(encoder):
        from .orin_shared_mtp_wire import Client as MtpBatchClient
        if isinstance(getattr(lifecycle, '_client', None), MtpBatchClient):
            raise ValueError('Hard thinking budgets are unavailable on the sampled-MTP batch lane')


def in_reasoning(parser):
    return bool(parser is not None and (parser.state in ('reasoning', 'rcall') or
                                         getattr(parser, 'reasoning_now', False)))


class ThinkingBudget:
    """Count model tokens and choose a clean boundary for one hard wrap-up."""
    def __init__(self, budget, thinking, parser, encoder, session):
        self.budget = budget if (thinking and type(budget) is int and budget > 0 and parser is not None
                                 and callable(encoder) and callable(getattr(session, 'continue_run', None))) else None
        self.encoder = encoder
        self.thought = 0

    def count(self, parser):
        if self.budget is not None and in_reasoning(parser):
            self.thought += 1

    def wrap(self, parser, decoder, generated, maximum, held=False):
        if (self.budget is None or self.thought < self.budget or held or not in_reasoning(parser)
                or not parser.clean):
            return None
        getstate = getattr(decoder, 'getstate', None)
        if not callable(getstate) or getstate()[0]:
            return None
        from serve.server_parts.base import REASONING_WRAP_UP
        try:
            extra = self.encoder(REASONING_WRAP_UP)
        except (TypeError, ValueError, RecursionError) as exc:
            raise ValueError('Could not encode reasoning wrap-up') from exc
        if not isinstance(extra, (list, tuple)) or not extra or any(type(t) is not int or t < 0 for t in extra):
            raise ValueError('Invalid reasoning wrap-up encoding')
        extra = list(extra)
        self.budget = None
        return extra, maximum - generated - len(extra)
