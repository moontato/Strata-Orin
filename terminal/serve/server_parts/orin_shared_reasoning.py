"""Reasoning controls for the Orin shared-KV HTTP routes."""
from serve.qwen4_dialect import EFFORT

BUDGET_FIELDS = ('reasoning_budget_tokens', 'thinking_budget', 'thinking_token_budget', 'thinking_budget_tokens')


def budget_of(body, thinking=None):
    """Validate every supplied budget; the first top-level alias takes precedence over thinking.budget_tokens."""
    values = [body[name] for name in BUDGET_FIELDS if name in body]
    if isinstance(thinking, dict) and 'budget_tokens' in thinking:
        values.append(thinking['budget_tokens'])
    if any(type(value) is not int or value < 0 for value in values):
        raise ValueError('reasoning budget must be a non-negative integer')
    return values[0] if values else None


def reasoning(effort, budget, default=False):
    """Return (thinking enabled, Qwen4 effort), with explicit effort ahead of a budget hint."""
    if effort is not None and effort != 'default':
        if not isinstance(effort, str) or effort not in EFFORT:
            raise ValueError('invalid reasoning effort')
        level = EFFORT[effort]
        return level is not None, level
    if effort == 'default':
        return True, None
    if budget is not None:
        # The shared-KV wire has no mid-generation HOLD_KEY cutoff: budgets steer the native effort tier instead.
        if budget == 0:
            return False, None
        return True, 'low' if budget <= 2048 else 'high' if budget <= 16384 else 'xhigh'
    return bool(default), None
