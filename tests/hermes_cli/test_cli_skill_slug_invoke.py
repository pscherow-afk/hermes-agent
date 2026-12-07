"""Vibe #2: explicit skill invocation by slug (`/<skill-slug>` and `/skills <slug>`).

Covers the two real gaps in the named files:
- `hermes_cli/cli_commands_mixin.py::_handle_skills_command` gains a slug-invocation branch.
- `hermes_cli/gateway_mutations.py::slash_mutation` gains a `skill` operation.
- `hermes_cli/gateway_chat_view.py::command` routes `/<skill>` to submit the built message.

Messaging gateway (`/<skill>` via `_hm_skill_slash_rewrite`) is exercised by the existing
`tests/gateway/test_skill_slash_native_boundary.py` / `test_messaging_slash_command_fifo.py`.

NOTE: these unit tests stub the `cli` and `agent.skill_commands` modules so the real Hermes
home is never touched (the test harness refuses real-home file I/O).
"""
import asyncio
import sys
import types
from types import SimpleNamespace
from unittest.mock import AsyncMock, MagicMock, patch

from hermes_cli.cli_commands_mixin import CLICommandsMixin
from hermes_cli.gateway_client import GatewayClientError


def _fake_modules(resolve_returns):
    """Register throwaway `cli` and `agent.skill_commands` modules to avoid real-home I/O."""
    fake_cli = types.ModuleType("cli")
    fake_cli.ChatConsole = object  # placeholder; only used as a constructor arg in fallthrough
    fake_skills = types.ModuleType("agent.skill_commands")
    fake_skills.resolve_skill_command_key = lambda slug: resolve_returns
    fake_skills.build_skill_invocation_message = lambda *a, **k: "[demo skill] hello"
    return {"cli": fake_cli, "agent.skill_commands": fake_skills}


# --------------------------------------------------------------------------- #
# CLI: /skills <slug> invokes the named skill as an explicit task context
# --------------------------------------------------------------------------- #
def test_cli_skills_slug_invokes_skill():
    cli = SimpleNamespace(agent=None, _queue_prompt_turn=MagicMock())
    bound = CLICommandsMixin._handle_skills_command.__get__(cli)

    with patch.dict(sys.modules, _fake_modules("/demo")):
        bound("/skills demo hello")

    cli._queue_prompt_turn.assert_called_once()
    msg, cmd = cli._queue_prompt_turn.call_args.args
    assert msg == "[demo skill] hello"
    assert cmd == "/skills demo"


def test_cli_skills_slug_unknown_falls_through_to_handle():
    fake_handle = MagicMock()
    cli = SimpleNamespace(agent=None, _queue_prompt_turn=MagicMock())
    bound = CLICommandsMixin._handle_skills_command.__get__(cli)

    with patch.dict(sys.modules, _fake_modules(None)), \
         patch("hermes_cli.gateway_tools.handle_skills_slash", fake_handle):
        bound("/skills list")

    cli._queue_prompt_turn.assert_not_called()
    fake_handle.assert_called_once()


def test_cli_skills_no_args_unchanged():
    fake_handle = MagicMock()
    cli = SimpleNamespace(agent=None, _queue_prompt_turn=MagicMock())
    bound = CLICommandsMixin._handle_skills_command.__get__(cli)

    with patch.dict(sys.modules, _fake_modules(None)), \
         patch("hermes_cli.gateway_tools.handle_skills_slash", fake_handle):
        bound("/skills")

    cli._queue_prompt_turn.assert_not_called()
    fake_handle.assert_called_once()


# --------------------------------------------------------------------------- #
# gateway_mutations: slash_mutation gains a `skill` operation
# --------------------------------------------------------------------------- #
def test_slash_mutation_skill_returns_skill_operation():
    from hermes_cli.gateway_mutations import slash_mutation

    with patch("agent.skill_commands.resolve_skill_command_key", return_value="/demo"), \
         patch("agent.skill_commands.build_skill_invocation_message",
               return_value="[demo] hi"):
        operation, payload = slash_mutation("/demo", "hi")

    assert operation == "skill"
    assert payload["message"] == "[demo] hi"
    assert payload["name"] == "demo"


def test_slash_mutation_unknown_skill_raises():
    from hermes_cli.gateway_mutations import slash_mutation

    with patch("agent.skill_commands.resolve_skill_command_key", return_value=None):
        try:
            slash_mutation("/not-a-skill", "")
        except GatewayClientError:
            return
        raise AssertionError("expected GatewayClientError")


def test_slash_mutation_builtin_still_works():
    from hermes_cli.gateway_mutations import slash_mutation

    # 'branch' without extra args still returns the branch operation.
    operation, payload = slash_mutation("/branch", "")
    assert operation == "branch"
    assert payload == {}


# --------------------------------------------------------------------------- #
# gateway_chat_view: /<skill> routes to submit (desktop/TUI chat view)
# --------------------------------------------------------------------------- #
def test_gateway_chat_view_skill_slug_submits():
    from hermes_cli.gateway_chat_view import GatewayChatView

    view = GatewayChatView.__new__(GatewayChatView)
    view.session_id = "s1"
    view.client = MagicMock()
    view.client.rpc = AsyncMock()
    view.submit = AsyncMock()

    msg = "[demo] hello"
    with patch("agent.skill_commands.resolve_skill_command_key", return_value="/demo"), \
         patch("hermes_cli.gateway_mutations.slash_mutation",
               return_value=("skill", {"message": msg, "name": "demo"})):
        result = asyncio.run(view.command("/demo hello"))

    assert result is True
    view.submit.assert_awaited_once_with(msg)


def test_gateway_chat_view_unknown_slug_not_submitted():
    from hermes_cli.gateway_chat_view import GatewayChatView

    view = GatewayChatView.__new__(GatewayChatView)
    view.session_id = "s1"
    view.client = MagicMock()
    view.client.rpc = AsyncMock()
    view.submit = AsyncMock()

    with patch("agent.skill_commands.resolve_skill_command_key", return_value=None), \
         patch("hermes_cli.gateway_chat_commands.run_command", AsyncMock(return_value=True)):
        result = asyncio.run(view.command("/not-a-skill hello"))

    assert result is True
    view.submit.assert_not_awaited()
