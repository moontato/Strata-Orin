"""Tool-choice helpers for Orin shared serving.

Unlike upstream's mid-generation injection, this lane has no wire operation to inject tokens while decoding.
A forced tool opening therefore goes into the prompt and forced turns skip thinking.
"""
from serve.frontend import forced_call, tool_choice_of


def select_tools(choice, prompt_tools, callable_tools=None):
    if tool_choice_of(choice)[0] == 'none':
        return None, None, None
    return prompt_tools, callable_tools, forced_call(choice, prompt_tools, callable_tools)


def append_force(prompt, force, encode_text):
    if force is None:
        return prompt
    if not callable(encode_text):
        raise ValueError('Forced tool calls require a tokenizer encoder')
    try:
        suffix = encode_text(force)
    except (TypeError, ValueError, RecursionError) as exc:
        raise ValueError('Could not encode forced tool call') from exc
    if not isinstance(suffix, (list, tuple)) or not suffix or any(type(x) is not int or x < 0 for x in suffix):
        raise ValueError('Invalid forced tool call encoding')
    return list(prompt) + list(suffix)
