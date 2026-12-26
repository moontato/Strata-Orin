"""Anthropic prompt token counting for the opt-in Orin shared server.

Counting renders the prompt but never acquires a lifecycle owner or runs the engine.
"""
from serve.frontend import _has_image, anthropic_to_messages


def handle_count_tokens(handler, body, *, model, render_prompt, render_thinking,
                        render_tools, picture_stager, picture_thinking, picture_tools):
    if not isinstance(body, dict) or ('model' in body and body['model'] != model):
        return handler._error(400, 'Invalid model or request')
    messages = body.get('messages')
    if (not isinstance(messages, list) or not messages or
            any(not isinstance(message, dict) or message.get('role') not in ('user', 'assistant', 'system')
                or not isinstance(message.get('content'), (str, list)) for message in messages)):
        return handler._error(400, 'Invalid messages')
    try:
        # The upstream converter adds derived fields to its request; keep this handler's body unchanged.
        converted, tools, kwargs = anthropic_to_messages(dict(body), True)
    except (ValueError, TypeError, KeyError, AttributeError, RecursionError):
        return handler._error(400, 'Invalid messages or tools')
    try:
        thinking = kwargs.get('enable_thinking', True)
        pictures = any(_has_image(message.get('content')) for message in converted)
        if pictures and picture_stager is None:
            return handler._error(400, 'Images are not enabled on this serving route')
        render = picture_stager if pictures else render_prompt
        supports_thinking = picture_thinking if pictures else render_thinking
        supports_tools = picture_tools if pictures else render_tools
        if tools and not supports_tools:
            return handler._error(400, 'Tool definitions are not supported by this renderer')
        render_kwargs = {}
        if thinking and supports_thinking:
            render_kwargs['enable_thinking'] = True
        if tools:
            render_kwargs['tools'] = tools
        if pictures:
            # anthropic_to_messages has already flattened each image source to a string.  The Orin stager
            # prepares raw image parts itself, so present that string in its accepted image_url form.
            staged_messages = []
            for message in converted:
                content = message.get('content')
                if isinstance(content, list):
                    content = [({'type': 'image_url', 'image_url': {'url': part['source']}}
                                if isinstance(part, dict) and part.get('type') == 'image'
                                and isinstance(part.get('source'), str) else part) for part in content]
                    message = {**message, 'content': content}
                staged_messages.append(message)
            prompt, images = render(staged_messages, **render_kwargs)
            if not isinstance(images, list) or not images:
                raise ValueError('prompt and pictures do not match')
        else:
            prompt = render(converted, **render_kwargs)
        if not isinstance(prompt, (list, tuple)) or not prompt:
            raise ValueError('invalid rendered prompt')
    except (ValueError, TypeError, RecursionError):
        return handler._error(400, 'Could not render prompt or read its image')
    return handler._json(200, {'input_tokens': len(prompt)})
