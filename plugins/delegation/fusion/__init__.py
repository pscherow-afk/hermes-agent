"""Fusion delegation backend (``delegation.backend: fusion``).

Per-task model selection by explicit tier. Each ``delegate_task`` task may carry
``model_tier: cheap | balanced | strong``; the tier maps to a route pulled from
``delegation.backends.fusion.tiers`` in config.yaml. An unknown or unconfigured tier
refuses the task (fails closed) rather than silently inheriting the parent route,
so a misconfiguration surfaces as a tool error, never as a wrong-model child.
"""

from __future__ import annotations

from typing import Any, Mapping

from agent.delegation_provider import (
    DelegationProvider,
    DelegationRouteError,
    ROUTE_KEYS,
)

#: The tiers fusion understands, always offered in the schema. A tier only resolves when it is
#: configured under ``backends.fusion.tiers``; an offered-but-unconfigured tier fails closed.
TIERS = ("cheap", "balanced", "strong")

#: Used when a task omits ``model_tier``. Must itself be configured, else the task is refused
#: (fails closed) — fusion never silently falls back to the parent route.
DEFAULT_TIER = "balanced"


class FusionDelegationProvider(DelegationProvider):
    """Route each task to a model chosen by its explicit ``model_tier``."""

    @property
    def name(self) -> str:
        return "fusion"

    @property
    def display_name(self) -> str:
        return "Fusion"

    @property
    def summary(self) -> str:
        return (
            "Each subagent's model is picked per task from delegation.backends.fusion.tiers "
            "by an explicit model_tier (cheap | balanced | strong)."
        )

    def task_parameters(self, config: Mapping[str, Any]) -> dict[str, dict[str, Any]]:
        tiers = self.settings(config).get("tiers") or {}
        described = ", ".join(
            f"{t} ({tiers[t].get('model', t)})" for t in TIERS if isinstance(tiers.get(t), Mapping)
        )
        description = (
            "Model power for this task: cheap (routine extraction/format/summarize), "
            f"balanced (default), strong (design/review/security). "
            + (f"Configured: {described}. " if described else
               "No tiers configured yet under delegation.backends.fusion.tiers. ")
            + f"Omit for the default ({DEFAULT_TIER})."
        )
        return {
            "model_tier": {
                "type": "string",
                "enum": list(TIERS),
                "description": description,
            }
        }

    def description(self, config: Mapping[str, Any]) -> str:
        tiers = self.settings(config).get("tiers") or {}
        if not tiers:
            return ("Fusion is enabled but no tiers are configured under "
                    "delegation.backends.fusion.tiers; every task will be refused until you add at least one.")
        return "Pick a `model_tier` per task to choose its subagent model."

    def route_task(self, task: Mapping[str, Any], config: Mapping[str, Any]) -> dict[str, Any]:
        tiers = self.settings(config).get("tiers") or {}
        tier = task.get("model_tier") or DEFAULT_TIER
        if tier not in TIERS:
            raise DelegationRouteError(
                f"model_tier '{tier}' is not one of {', '.join(TIERS)}. Send a valid tier.")
        spec = tiers.get(tier)
        if not isinstance(spec, Mapping):
            configured = ", ".join(sorted(tiers)) or "none"
            raise DelegationRouteError(
                f"model_tier '{tier}' is not configured under delegation.backends.fusion.tiers "
                f"(have: {configured}). Add it to config.yaml, or send a configured tier.")
        route: dict[str, Any] = {}
        for key in ROUTE_KEYS:
            if key == "label":
                continue
            value = spec.get(key)
            if value is not None:
                route[key] = value
        route["label"] = f"fusion:{tier}"
        return route


def register(ctx) -> None:
    ctx.register_delegation_provider(FusionDelegationProvider())
