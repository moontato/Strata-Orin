#!/usr/bin/env python3
"""Guard exact async checkpoint-buffer joins before publish, restore and release paths."""
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def violations(generate, state):
    errors = []
    save = generate.find('conversation_checkpoint_save(checkpoint, s, g, err)')
    if save < 0:
        errors.append('serving checkpoint save call missing')
    else:
        body = generate[save:save + 5000]
        checked = 'conversation_checkpoint_join_checked(checkpoint.gdn.data())'
        if body.count(checked) != 2:
            errors.append('save success/failure must join the original GDN buffer')
        first_join = body.find(checked)
        second_join = body.find(checked, first_join + len(checked)) if first_join >= 0 else -1
        failure_return = body.find('return false;', first_join + len(checked)) if first_join >= 0 else -1
        move = body.find('gdn = std::move(checkpoint.gdn)')
        if first_join < 0 or failure_return < first_join or second_join < failure_return or move < second_join:
            errors.append('both save outcomes must join before return or chain publication')
        if 'serving checkpoint save completion unknown' not in body:
            errors.append('failed asynchronous save completion must fail-stop')

    restore = generate.find('conversation_checkpoint_restore(checkpoint, s, g, err)')
    if restore < 0:
        errors.append('serving checkpoint restore call missing')
    else:
        # Read the whole restore callback, not a fixed character count: what must hold is that the join comes first
        # inside it, and the callback has grown since this guard was written.
        start = generate.rfind('auto checkpoint_restore = [&](', 0, restore)
        if start < 0:
            errors.append('serving checkpoint restore lambda not found before its restore call')
        before = generate[max(0, start):restore]
        if 'conversation_checkpoint_join_checked(gdn.data())' not in before:
            errors.append('restore must join the original record buffer before copying it')
        if 'serving checkpoint restore completion unknown' not in before:
            errors.append('failed asynchronous restore completion must fail-stop')

    checked_impl = state.find('bool conversation_checkpoint_join_checked(const void* only)')
    if checked_impl < 0:
        errors.append('checked async join implementation missing')
    else:
        body = state[checked_impl:checked_impl + 500]
        if 'join_locked(a, only)' not in body or 'return join_locked' not in body:
            errors.append('checked join must return the matching future completion result')
    join = state.find('bool join_locked(CkptAsync& a, const void* only)')
    if join < 0:
        errors.append('asynchronous join status missing')
    else:
        body = state[join:join + 900]
        if 'a.pending.get()' not in body or 'catch (...)' not in body or 'return false' not in body:
            errors.append('async future failure/exception must be reported as incomplete')
    return errors


def main():
    generate = (ROOT / 'engine/src/program/generate.cpp').read_text()
    state = (ROOT / 'engine/src/core/conversation_state.cpp').read_text()
    errors = violations(generate, state)
    if errors:
        raise SystemExit('Orin checkpoint async lifetime guard failed: ' + '; '.join(errors))

    checked = 'conversation_checkpoint_join_checked(checkpoint.gdn.data())'
    assert violations(generate.replace(checked, 'conversation_checkpoint_join(checkpoint.gdn.data())', 1), state)
    restore_checked = 'conversation_checkpoint_join_checked(gdn.data())'
    assert violations(generate.replace(restore_checked, 'conversation_checkpoint_join(gdn.data())', 1), state)
    join_result = 'return join_locked(a, only);'
    assert violations(generate, state.replace(join_result, '(void) join_locked(a, only);'))
    print('Orin checkpoint asynchronous lifetime guard: save failure, publication, restore, and join status passed')


if __name__ == '__main__':
    main()
