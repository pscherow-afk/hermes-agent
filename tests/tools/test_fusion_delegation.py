"""delegation.backend: fusion — per-task model selection by explicit model_tier.

Real discovery through PluginManager against a temp HERMES_HOME, real delegate_task, real
credential resolution; only child construction/run are stubbed where a test reads what they were
handed. Mirrors tests/tools/test_delegation_backends.py but exercises the bundled fusion backend.
"""

import json
import types

import hermes_yaml as yaml
import pytest

from pathlib import Path

from hermes_cli import plugins as plugins_mod
from hermes_cli.plugins import PluginManager

REPO_PLUGINS = Path(__file__).resolve().parents[2] / "plugins"

# Distinct, obviously-different models so a routing mistake is unmistakable.
# Each tier carries a self-contained route (base_url + api_key) like the
# test_delegation_backends.py template, so credential resolution succeeds in the
# temp home; the child build/run are stubbed anyway, so the values are dummies.
FUSION_TIERS = {
    "cheap": {"base_url": "http://127.0.0.1:9/v1", "api_key": "k-cheap",
              "model": "fusion-cheap-model", "reasoning_effort": "none"},
    "balanced": {"base_url": "http://127.0.0.1:9/v1", "api_key": "k-balanced",
                 "model": "fusion-balanced-model", "reasoning_effort": "medium"},
    "strong": {"base_url": "http://127.0.0.1:9/v1", "api_key": "k-strong",
               "model": "fusion-strong-model", "reasoning_effort": "high"},
}


def _home(tmp_path, monkeypatch, delegation: dict):
    home = tmp_path / ".hermes"
    home.mkdir(parents=True)
    (home / "config.yaml").write_text(yaml.safe_dump(
        {"plugins": {"enabled": [], "disabled": []}, "delegation": delegation}),
        encoding="utf-8")
    # Bundled plugins: only the delegation category (the default + fusion strategies are bundled).
    bundled = tmp_path / "bundled"
    bundled.mkdir()
    (bundled / "delegation").symlink_to(REPO_PLUGINS / "delegation", target_is_directory=True)
    monkeypatch.setenv("HOME", str(tmp_path / "os-home"))
    monkeypatch.setenv("HERMES_HOME", str(home))
    monkeypatch.setattr(plugins_mod, "get_bundled_plugins_dir", lambda: bundled)
    manager = PluginManager()
    manager.discover_and_load()
    return home, manager


def _definition():
    import tools.delegate_task_tool  # registers delegate_task
    from tools.registry import registry
    return registry.get_definitions({"delegate_task"})[0]["function"]


def _task_props(definition):
    return definition["parameters"]["properties"]["tasks"]["items"]["properties"]


@pytest.fixture
def recorded(monkeypatch):
    """Record what each child is built with; children 'complete' immediately."""
    from agent.subagents import spawn as dt
    built = []

    def build(**kwargs):
        built.append(kwargs)
        return types.SimpleNamespace(tool_progress_callback=None, model=kwargs.get("model"))

    monkeypatch.setattr(dt, "_build_child_preserving_parent_tools", build)
    monkeypatch.setattr(dt, "_run_single_child", lambda task_index, goal, child=None, parent_agent=None, **kw: {
        "task_index": task_index, "status": "completed", "summary": "ok", "api_calls": 1, "duration_seconds": 0})
    return built


def _parent(session_id="root"):
    return types.SimpleNamespace(session_id=session_id, model="parent-model", provider="openrouter",
                                 tool_progress_callback=None, _delegate_spinner=None, request_overrides={},
                                 _safe_print=lambda line: None)


def test_fusion_is_the_active_backend_and_exposes_the_tier_enum(tmp_path, monkeypatch):
    _, manager = _home(tmp_path, monkeypatch, {"backend": "fusion", "backends": {"fusion": {"tiers": FUSION_TIERS}}})
    try:
        from agent.delegation_registry import get_active_provider
        from agent.subagents.config import _load_config

        assert get_active_provider(_load_config()).name == "fusion"
        tier_param = _task_props(_definition())["model_tier"]
        assert tier_param["enum"] == ["cheap", "balanced", "strong"]
    finally:
        manager.unload()


def test_fusion_routes_different_tiers_to_different_models(tmp_path, monkeypatch, recorded):
    _, manager = _home(tmp_path, monkeypatch, {"backend": "fusion", "backends": {"fusion": {"tiers": FUSION_TIERS}}})
    try:
        from agent.subagents.spawn import delegate_task

        out = json.loads(delegate_task(tasks=[
            {"goal": "extract table from PDF", "model_tier": "cheap"},
            {"goal": "design retry schema + write tests", "model_tier": "strong"},
            {"goal": "summarize findings", "model_tier": "balanced"},
        ], parent_agent=_parent()))
        assert [r["status"] for r in out["results"]] == ["completed"] * 3

        cheap, strong, balanced = recorded
        # Each tier lands on its own configured model — different models, not a single inherited route.
        assert (cheap["model"], cheap["override_base_url"], cheap["override_api_key"], cheap["override_reasoning_effort"]) == (
            "fusion-cheap-model", "http://127.0.0.1:9/v1", "k-cheap", "none")
        assert (strong["model"], strong["override_base_url"], strong["override_api_key"], strong["override_reasoning_effort"]) == (
            "fusion-strong-model", "http://127.0.0.1:9/v1", "k-strong", "high")
        assert (balanced["model"], balanced["override_base_url"], balanced["override_api_key"], balanced["override_reasoning_effort"]) == (
            "fusion-balanced-model", "http://127.0.0.1:9/v1", "k-balanced", "medium")
        assert cheap["model"] != strong["model"] != balanced["model"]
    finally:
        manager.unload()


def test_fusion_per_task_route_isolation(tmp_path, monkeypatch, recorded):
    """Interleaved tiers keep their own route per task index — no leakage between siblings."""
    _, manager = _home(tmp_path, monkeypatch, {"backend": "fusion", "backends": {"fusion": {"tiers": FUSION_TIERS}}})
    try:
        from agent.subagents.spawn import delegate_task

        out = json.loads(delegate_task(tasks=[
            {"goal": "task-0 strong tier", "model_tier": "strong"},
            {"goal": "task-1 cheap tier", "model_tier": "cheap"},
            {"goal": "task-2 strong tier", "model_tier": "strong"},
        ], parent_agent=_parent()))
        assert [r["status"] for r in out["results"]] == ["completed"] * 3
        assert [b["model"] for b in recorded] == [
            "fusion-strong-model", "fusion-cheap-model", "fusion-strong-model"]
    finally:
        manager.unload()


def test_fusion_unknown_tier_refuses_that_task_alone(tmp_path, monkeypatch, recorded):
    """Fails closed: a tier outside the enum is refused (tool error), siblings still run."""
    _, manager = _home(tmp_path, monkeypatch, {"backend": "fusion", "backends": {"fusion": {"tiers": FUSION_TIERS}}})
    try:
        from agent.subagents.spawn import delegate_task

        out = json.loads(delegate_task(tasks=[
            {"goal": "unknown tier task goal", "model_tier": "ultra"},
            {"goal": "extract table rows now", "model_tier": "cheap"},
        ], parent_agent=_parent()))
        unknown, cheap = out["results"]
        assert unknown["status"] == "error"
        assert "must be one of cheap, balanced, strong" in unknown["error"]
        assert cheap["status"] == "completed"
        assert recorded[-1]["model"] == "fusion-cheap-model"
    finally:
        manager.unload()


def test_fusion_unconfigured_but_valid_tier_refuses_at_route(tmp_path, monkeypatch, recorded):
    """A tier in the enum but missing from config fails closed at route time, never silently inherits."""
    tiers = {k: FUSION_TIERS[k] for k in ("cheap", "strong")}  # balanced omitted
    _, manager = _home(tmp_path, monkeypatch, {"backend": "fusion", "backends": {"fusion": {"tiers": tiers}}})
    try:
        from agent.subagents.spawn import delegate_task

        out = json.loads(delegate_task(tasks=[
            {"goal": "balanced tier task goal", "model_tier": "balanced"},  # valid enum, but not configured
            {"goal": "extract table rows now", "model_tier": "cheap"},
        ], parent_agent=_parent()))
        refused, cheap = out["results"]
        assert refused["status"] == "error"
        assert "delegation.backends.fusion.tiers" in refused["error"]
        assert cheap["status"] == "completed"
        assert recorded[-1]["model"] == "fusion-cheap-model"
    finally:
        manager.unload()


def test_fusion_without_any_tiers_refuses_every_task(tmp_path, monkeypatch, recorded):
    """Fusion enabled but unconfigured refuses all tasks — no quiet fallthrough to the parent route."""
    from agent.subagents.spawn import delegate_task

    _, manager = _home(tmp_path / "a", monkeypatch, {"backend": "fusion", "backends": {"fusion": {}}})
    try:
        out = json.loads(delegate_task(tasks=[{"goal": "cheap tier task goal", "model_tier": "cheap"}], parent_agent=_parent()))
        # All tasks refused -> a top-level tool error, never a silent parent fallback.
        assert "error" in out and "delegation.backends.fusion.tiers" in out["error"]
        assert len(recorded) == 0  # no child was ever built
    finally:
        manager.unload()
