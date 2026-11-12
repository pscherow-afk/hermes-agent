"""A creation receipt whose frozen policy would not restore must fail at session creation
with the offending field named, never persist garbage that only blows up later at worker
start as an opaque ``storage_unavailable`` (#140099 / t_31eb22da).
"""
import json

import pytest

from hermes_state_runtime import RuntimeStoreError


def _valid_policy(**over):
    """A minimal but fully valid ``restore_policy`` input (a ``LocalSessionPolicy`` as a dict)."""
    policy = {
        'source': 'cli', 'platform': 'cli', 'cwd': '/tmp', 'model': 'gpt-4',
        'toolsets': [], 'config_json': '{}', 'request_json': '{}',
        # local backend requires TERMINAL_CWD to equal cwd
        'terminal_json': json.dumps({'TERMINAL_CWD': '/tmp'}),
        'safe_mode': False, 'ignore_user_config': False, 'coding_posture': False,
        'skills_prompt': None, 'client_env_json': None, 'client_env_remote': False,
        'client_env_rules_json': None, 'edit_approval_policy': 'ask',
        'credential_ref': None, 'config_secret_ref': None,
    }
    policy.update(over)
    return policy


@pytest.mark.parametrize('field,over', [
    ('model', {'model': ''}),
    ('model', {'model': None}),
    ('cwd', {'cwd': 'relative'}),
    ('toolsets', {'toolsets': 'not-a-list'}),
    ('toolsets', {'toolsets': ['ok', 1]}),
    ('safe_mode', {'safe_mode': 'yes'}),
    ('source', {'source': 'nope'}),
    ('platform', {'platform': 'desktop'}),  # cli source must map to cli platform
    ('edit_approval_policy', {'edit_approval_policy': 'bogus'}),
    ('config_json', {'config_json': '[]'}),
    ('request_json', {'request_json': 'null'}),
    ('terminal_json', {'terminal_json': json.dumps({'TERMINAL_CWD': '/elsewhere'})}),
])
def test_restore_policy_names_invalid_field(field, over):
    from gateway.session_policy import restore_policy
    with pytest.raises(RuntimeStoreError) as ei:
        restore_policy(_valid_policy(**over))
    assert ei.value.field == field, (ei.value.field, ei.value.detail)
    assert ei.value.reason == 'storage_unavailable'


def test_restore_policy_accepts_valid():
    from gateway.session_policy import restore_policy
    policy = restore_policy(_valid_policy())
    assert policy.model == 'gpt-4'
    assert policy.platform == 'cli'


def test_validate_receipt_policy_guard_refuses_bad_model():
    from hermes_state_local import validate_receipt_policy
    validate_receipt_policy({'policy': _valid_policy()})  # valid: no raise
    with pytest.raises(RuntimeStoreError) as ei:
        validate_receipt_policy({'policy': _valid_policy(model='')})
    assert ei.value.field == 'model'
    assert ei.value.reason == 'invalid_params'


def test_validate_receipt_policy_guard_names_every_field():
    from hermes_state_local import validate_receipt_policy
    for field, over in (('cwd', {'cwd': 'x'}), ('toolsets', {'toolsets': 1}),
                        ('source', {'source': '??'}), ('edit_approval_policy', {'edit_approval_policy': 'x'})):
        with pytest.raises(RuntimeStoreError) as ei:
            validate_receipt_policy({'policy': _valid_policy(**over)})
        assert ei.value.field == field, (field, ei.value.field, ei.value.detail)
        assert ei.value.reason == 'invalid_params'
