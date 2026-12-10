"""OpenRouter credit-limited 402: parse the affordable budget and cap the broadcast output size.

Two independent fixes live here:

1. **Recovery (already in the fork, asserted here).** A credit-limited OpenRouter 402
   (``...but can only afford 5965``) is a *billing* verdict whose fix is to retry once with a
   smaller ``max_tokens`` — not to fail the task. ``agent.auxiliary_client._affordable_max_tokens_from_error``
   extracts the affordable budget (minus a safety margin) and ``agent.turn_recovery._clamp_to_affordable_budget``
   parks it on ``agent._ephemeral_max_output_tokens`` so the retry goes out under budget.

2. **Preventive cap (this change).** The OpenRouter profile now sets ``default_max_tokens=32768`` so the
   transport no longer broadcasts the model's full context window (e.g. 131072) as the requested output cap
   when the caller omits ``max_tokens``. A lower broadcast cap keeps routine turns off the 402 wire shape
   when credit is merely *moderate* (not exhausted); the recovery path above still handles genuine shortfall.

Both are behaviour contracts: a specific OpenRouter wording must parse to a specific budget, the clamp must
lower the outgoing cap, and the profile cap must reach the wire via ``_apply_max_tokens``.
"""

from __future__ import annotations

import importlib.util
import os
import types
from pathlib import Path

import pytest


_REPO_ROOT = Path(__file__).resolve().parents[2]
_OPENROUTER_PLUGIN = _REPO_ROOT / "plugins" / "model-providers" / "openrouter" / "__init__.py"


def _load_openrouter_profile():
    spec = importlib.util.spec_from_file_location("or_profile_mod", _OPENROUTER_PLUGIN)
    assert spec is not None, f"cannot load plugin at {_OPENROUTER_PLUGIN}"
    mod = importlib.util.module_from_spec(spec)
    assert spec.loader is not None
    spec.loader.exec_module(mod)
    return mod.openrouter


# ── Part 1: OpenRouter 402 parsing ──────────────────────────────────────────

def test_parse_openrouter_402_budget_from_error():
    from agent.model_metadata import parse_available_output_tokens_from_error

    msg = (
        "This request requires more credits, or fewer max_tokens. "
        "You requested up to 131072 tokens, but can only afford 5965."
    )
    assert parse_available_output_tokens_from_error(msg) == 5965


def test_parse_openrouter_402_budget_with_thousands_separator():
    from agent.model_metadata import parse_available_output_tokens_from_error

    # OpenRouter renders the figure with a thousands separator in some locales/paths.
    assert parse_available_output_tokens_from_error("can only afford 5,965 tokens") == 5965


def test_parseable_signal_includes_can_only_afford():
    from agent.model_metadata import _PARSEABLE_OUTPUT_CAP_SIGNALS

    assert ("can only afford",) in _PARSEABLE_OUTPUT_CAP_SIGNALS


def test_recovery_affordable_budget_applies_margin():
    """The retry path lowers the cap to (affordable - margin) so provider-side rounding can't 402 it again."""
    from agent.auxiliary_client import _affordable_max_tokens_from_error

    msg = "You requested up to 131072 tokens, but can only afford 5965."
    # 5965 - _AFFORDABLE_RETRY_MARGIN_TOKENS (64) = 5901
    assert _affordable_max_tokens_from_error(Exception(msg)) == 5901


def test_clamp_to_affordable_budget_parks_ephemeral_cap():
    """End-to-end of the recovery branch: a fake 402 sets agent._ephemeral_max_output_tokens."""
    from agent.error_classifier import FailoverReason
    from agent.turn_recovery import _clamp_to_affordable_budget

    class _Retry:
        affordable_402_clamp_attempted = False

    class _Classified:
        reason = FailoverReason.billing

    class _Agent:
        _ephemeral_max_output_tokens = None
        log_prefix = ""
        _vprint = staticmethod(lambda *a, **k: None)  # swallow the recovery notice

    agent = _Agent()
    _retry = _Retry()
    _classified = _Classified()
    api_error = Exception(
        "This request requires more credits, or fewer max_tokens. "
        "You requested up to 131072 tokens, but can only afford 5965."
    )

    recovered = _clamp_to_affordable_budget(agent, api_error, _classified, _retry)
    assert recovered is True
    assert agent._ephemeral_max_output_tokens == 5901
    assert _retry.affordable_402_clamp_attempted is True


def test_clamp_only_runs_once():
    """A second credit-limited 402 must NOT re-clamp — it's genuine exhaustion, end the turn."""
    from agent.error_classifier import FailoverReason
    from agent.turn_recovery import _clamp_to_affordable_budget

    class _Retry:
        affordable_402_clamp_attempted = True  # already attempted

    class _Classified:
        reason = FailoverReason.billing

    class _Agent:
        _ephemeral_max_output_tokens = None

    agent = _Agent()
    recovered = _clamp_to_affordable_budget(agent, Exception("can only afford 100"), _Classified(), _Retry())
    assert recovered is False
    assert agent._ephemeral_max_output_tokens is None


# ── Part 2: preventive default_max_tokens on the OpenRouter profile ──────────

def test_openrouter_profile_default_max_tokens_is_set():
    profile = _load_openrouter_profile()
    assert profile.get_max_tokens("openai/gpt-4o") == 32768
    # Per-model override hook returns the same static cap (no catalog lookup yet).
    assert profile.get_max_tokens("anthropic/claude-sonnet-4.6") == 32768


def test_apply_max_tokens_broadcasts_profile_cap():
    from agent.transports.chat_completions import _apply_max_tokens

    profile = _load_openrouter_profile()
    params = {"max_tokens_param_fn": lambda v: {"max_tokens": v}}
    api_kwargs: dict = {}
    _apply_max_tokens(api_kwargs, "openai/gpt-4o", None, params, types.SimpleNamespace(max_tokens_param=None), profile_max=profile.get_max_tokens("openai/gpt-4o"))
    assert api_kwargs.get("max_tokens") == 32768


def test_apply_max_tokens_none_profile_does_not_broadcast_cap():
    """Before the fix the profile returned None here, so OpenRouter applied its 131072 window max."""
    from agent.transports.chat_completions import _apply_max_tokens

    params = {"max_tokens_param_fn": lambda v: {"max_tokens": v}}
    api_kwargs: dict = {}
    _apply_max_tokens(api_kwargs, "openai/gpt-4o", None, params, types.SimpleNamespace(max_tokens_param=None), profile_max=None)
    assert "max_tokens" not in api_kwargs


def test_apply_max_tokens_explicit_user_cap_wins_over_profile():
    """An explicit caller max_tokens must not be overridden by the profile default."""
    from agent.transports.chat_completions import _apply_max_tokens

    profile = _load_openrouter_profile()
    params = {
        "max_tokens_param_fn": lambda v: {"max_tokens": v},
        "max_tokens": 16000,  # e.g. an AI-Monitor digest that sets its own ceiling
    }
    api_kwargs: dict = {}
    _apply_max_tokens(api_kwargs, "openai/gpt-4o", None, params, types.SimpleNamespace(max_tokens_param=None), profile_max=profile.get_max_tokens("openai/gpt-4o"))
    assert api_kwargs.get("max_tokens") == 16000
