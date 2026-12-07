"""Tests for config-driven platform access policies at the gateway layer.

Background (#34515): WhatsApp (and the Weixin and QQ Bot plugins) expose a
documented config-driven access surface (``dm_policy`` / ``group_policy`` /
``allow_from`` / ``group_allow_from`` in ``PlatformConfig.extra``) and enforce
it at intake —
a message is dropped inside the adapter and never reaches the gateway unless it
already passed that policy.

The gateway's env-based allowlist check (``_is_user_authorized``) runs *after*
the adapter. Adapters that own their access policy declare
``enforces_own_access_policy`` (a ``BasePlatformAdapter`` property, default
``False``) so the gateway can honor a config-only ``dm_policy: allowlist`` /
``allow_from`` (which the adapter already enforced) instead of double-denying it
when no ``PLATFORM_ALLOWED_USERS`` env var is set.

Crucially, the flag is NOT a blanket "already authorized" pass. These adapters
default ``dm_policy`` / ``group_policy`` to ``"open"``, which forwards *every*
sender, so the gateway trusts the adapter only when its effective policy for the
chat type is an actual ``"allowlist"`` restriction. Trusting ``"open"`` here
admitted the whole external network with no operator-configured allowlist — the
fail-open SECURITY.md §2.6 forbids for network-exposed adapters ("an allowlist
is required for every enabled network-exposed adapter ... code paths that fail
open when no allowlist is configured are code bugs"). Open access requires an
explicit ``{PLATFORM}_ALLOW_ALL_USERS`` / ``GATEWAY_ALLOW_ALL_USERS`` opt-in.
"""

from types import SimpleNamespace
from unittest.mock import AsyncMock, MagicMock

import pytest

from gateway.config import GatewayConfig, Platform, PlatformConfig
from gateway.session import SessionSource


# Platforms whose adapters own their access policy at intake.
_OWN_POLICY_PLATFORMS = [
    Platform.WHATSAPP,
]


def _clear_auth_env(monkeypatch) -> None:
    for key in (
        "WHATSAPP_ALLOWED_USERS",
        "TELEGRAM_ALLOWED_USERS",
        "GATEWAY_ALLOWED_USERS",
        "GATEWAY_ALLOW_ALL_USERS",
        "WHATSAPP_ALLOW_ALL_USERS",
    ):
        monkeypatch.delenv(key, raising=False)


def _make_runner(platform: Platform, config: GatewayConfig, *, enforces: bool):
    """Build a bare GatewayRunner with one adapter for *platform*.

    ``enforces`` controls whether the adapter declares
    ``enforces_own_access_policy`` — i.e. whether it owns its access gate.
    """
    from gateway.run import GatewayRunner

    runner = object.__new__(GatewayRunner)
    runner.config = config
    adapter = SimpleNamespace(send=AsyncMock(), enforces_own_access_policy=enforces)
    runner.adapters = {platform: adapter}
    runner.pairing_store = MagicMock()
    runner.pairing_store.is_approved.return_value = False
    runner.pairing_store._is_rate_limited.return_value = False
    return runner, adapter


def _source(platform: Platform, *, chat_type: str = "dm") -> SessionSource:
    return SessionSource(
        platform=platform,
        user_id="some-user",
        chat_id="some-chat",
        user_name="tester",
        chat_type=chat_type,
    )


# ---------------------------------------------------------------------------
# Layer 1: the base-class contract and per-adapter overrides
# ---------------------------------------------------------------------------


def test_base_adapter_defaults_to_not_owning_access_policy():
    """Adapters that don't override the property delegate to the gateway."""
    from gateway.platforms.base import BasePlatformAdapter

    # The default lives on the base property descriptor.
    assert BasePlatformAdapter.enforces_own_access_policy.fget(object()) is False


@pytest.mark.parametrize(
    "module_path, class_name",
    [
        ("plugins.platforms.whatsapp.adapter", "WhatsAppAdapter"),
    ],
)
def test_own_policy_adapters_declare_the_flag(module_path, class_name):
    """The config-policy adapters override the flag to True."""
    import importlib

    module = importlib.import_module(module_path)
    adapter_cls = getattr(module, class_name)
    # Property is overridden on the subclass and returns True regardless of
    # instance state (it reflects a static capability, not runtime config).
    value = adapter_cls.enforces_own_access_policy.fget(object.__new__(adapter_cls))
    assert value is True


# ---------------------------------------------------------------------------
# Layer 2: gateway trusts the adapter-enforced flag
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("platform", _OWN_POLICY_PLATFORMS)
def test_own_policy_allowlist_authorized_without_env_allowlist(monkeypatch, platform):
    """A config-only ``dm_policy: allowlist`` is trusted without an env allowlist.

    The adapter only forwards an allowlisted sender under ``allowlist`` policy,
    so a message reaching the gateway *was* authorized for this specific sender.
    The gateway must honor that instead of double-denying (the #34515 case).
    """
    _clear_auth_env(monkeypatch)
    config = GatewayConfig(
        platforms={platform: PlatformConfig(enabled=True, extra={"dm_policy": "allowlist"})}
    )
    runner, _adapter = _make_runner(platform, config, enforces=True)

    assert runner._is_user_authorized(_source(platform)) is True


@pytest.mark.parametrize("platform", _OWN_POLICY_PLATFORMS)
def test_stored_route_cannot_reuse_prior_adapter_authorization(monkeypatch, platform):
    _clear_auth_env(monkeypatch)
    config = GatewayConfig(
        platforms={
            platform: PlatformConfig(
                enabled=True,
                extra={"dm_policy": "allowlist"},
            )
        }
    )
    runner, _adapter = _make_runner(platform, config, enforces=True)

    assert runner._is_user_authorized(
        _source(platform),
        allow_adapter_delegation=False,
    ) is False


@pytest.mark.parametrize("platform", _OWN_POLICY_PLATFORMS)
def test_own_policy_open_dm_authorized_with_gateway_allow_all(monkeypatch, platform):
    """Explicit ``GATEWAY_ALLOW_ALL_USERS`` unlocks ``dm_policy: open``."""
    _clear_auth_env(monkeypatch)
    monkeypatch.setenv("GATEWAY_ALLOW_ALL_USERS", "true")
    config = GatewayConfig(
        platforms={platform: PlatformConfig(enabled=True, extra={"dm_policy": "open"})}
    )
    runner, _adapter = _make_runner(platform, config, enforces=True)

    assert runner._is_user_authorized(_source(platform)) is True


@pytest.mark.parametrize("platform", _OWN_POLICY_PLATFORMS)
def test_own_policy_open_dm_not_authorized_without_allowlist(monkeypatch, platform):
    """``dm_policy: open`` forwards everyone → NOT authorization (SECURITY.md §2.6).

    With no env allowlist and no per-platform allow-all flag, an own-policy
    adapter running ``open`` (the default) must NOT fail open: the gateway falls
    through to default-deny so the whole external network can't reach the agent.
    """
    _clear_auth_env(monkeypatch)
    config = GatewayConfig(
        platforms={platform: PlatformConfig(enabled=True, extra={"dm_policy": "open"})}
    )
    runner, _adapter = _make_runner(platform, config, enforces=True)

    assert runner._is_user_authorized(_source(platform)) is False


@pytest.mark.parametrize("platform", _OWN_POLICY_PLATFORMS)
def test_own_policy_default_open_dm_is_fail_closed(monkeypatch, platform):
    """The adapters' *default* ``open`` policy (no config at all) fails closed.

    Operators who enable an own-policy adapter with only credentials get
    ``dm_policy = "open"`` resolved on the live adapter. Simulate that resolved
    state (empty config.extra, adapter ``_dm_policy = "open"``) and confirm the
    gateway denies — the do-nothing default must not be open to the world.
    """
    _clear_auth_env(monkeypatch)
    config = GatewayConfig(platforms={platform: PlatformConfig(enabled=True, extra={})})
    runner, adapter = _make_runner(platform, config, enforces=True)
    adapter._dm_policy = "open"  # as the live adapter resolves the default

    assert runner._is_user_authorized(_source(platform)) is False


@pytest.mark.parametrize("platform", _OWN_POLICY_PLATFORMS)
def test_own_policy_allowlist_authorized_for_group_chat(monkeypatch, platform):
    """A config-only ``group_policy: allowlist`` is trusted for group traffic."""
    _clear_auth_env(monkeypatch)
    config = GatewayConfig(
        platforms={platform: PlatformConfig(enabled=True, extra={"group_policy": "allowlist"})}
    )
    runner, _adapter = _make_runner(platform, config, enforces=True)

    assert runner._is_user_authorized(_source(platform, chat_type="group")) is True


@pytest.mark.parametrize("platform", _OWN_POLICY_PLATFORMS)
def test_own_policy_open_group_not_authorized_without_allowlist(monkeypatch, platform):
    """``group_policy: open`` is the same fail-open class as DM open → deny."""
    _clear_auth_env(monkeypatch)
    config = GatewayConfig(
        platforms={platform: PlatformConfig(enabled=True, extra={"group_policy": "open"})}
    )
    runner, _adapter = _make_runner(platform, config, enforces=True)

    assert runner._is_user_authorized(_source(platform, chat_type="group")) is False


@pytest.mark.parametrize(
    "module_path, class_name, dm_helper",
    [
        ("plugins.platforms.whatsapp.adapter", "WhatsAppAdapter", "_is_dm_allowed"),
    ],
)
def test_pairing_dm_policy_strict_intake_auth_denies_unknown(
    monkeypatch, module_path, class_name, dm_helper,
):
    """Default ``dm_policy: pairing`` must not admit senders via strict auth."""
    _clear_auth_env(monkeypatch)
    import importlib

    from gateway.config import PlatformConfig

    module = importlib.import_module(module_path)
    adapter_cls = getattr(module, class_name)
    adapter = adapter_cls(PlatformConfig(enabled=True, extra={"dm_policy": "pairing"}))
    assert getattr(adapter, dm_helper)("unknown-user") is False


# ---------------------------------------------------------------------------
# Layer 2b: `dm_policy: pairing` is NOT blanket-trusted
# ---------------------------------------------------------------------------
#
# Regression: Weixin documents ``dm_policy: pairing`` and declares
# ``enforces_own_access_policy=True``, but its intake helper only special-cases
# ``disabled`` / ``allowlist`` — ``pairing`` falls through and forwards the DM so
# the gateway can run its pairing handshake. With no env allowlist, the
# adapter-trust shortcut above then authorized *every* unpaired sender, silently
# degrading pairing mode to open access. The shortcut must skip pairing-mode DMs
# so an unpaired sender falls through to default-deny (and gets a pairing code).


# ---------------------------------------------------------------------------
# Layer 3: unauthorized-DM behavior reads config dm_policy
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    "dm_policy, expected",
    [
        ("allowlist", "ignore"),
        ("disabled", "ignore"),
        ("pairing", "pair"),
    ],
)
def test_unauthorized_dm_behavior_follows_config_dm_policy(monkeypatch, dm_policy, expected):
    """A restrictive dm_policy drops unauthorized DMs; pairing opts back in."""
    _clear_auth_env(monkeypatch)
    config = GatewayConfig(
        platforms={Platform.WHATSAPP: PlatformConfig(enabled=True, extra={"dm_policy": dm_policy})}
    )
    runner, _adapter = _make_runner(Platform.WHATSAPP, config, enforces=True)

    assert runner._get_unauthorized_dm_behavior(Platform.WHATSAPP) == expected


def test_unauthorized_dm_behavior_open_policy_keeps_default(monkeypatch):
    """``dm_policy: open`` is not restrictive → falls through to the default."""
    _clear_auth_env(monkeypatch)
    config = GatewayConfig(
        platforms={Platform.WHATSAPP: PlatformConfig(enabled=True, extra={"dm_policy": "open"})}
    )
    runner, _adapter = _make_runner(Platform.WHATSAPP, config, enforces=True)

    # No allowlist + no restrictive policy → open-gateway pairing default.
    assert runner._get_unauthorized_dm_behavior(Platform.WHATSAPP) == "pair"


# ---------------------------------------------------------------------------
# Layer 4: empty allowlist is default-deny (OpenClaw pattern B)
# ---------------------------------------------------------------------------


def test_open_policy_empty_allowlist_denies_at_intake(monkeypatch):
    """An own-policy adapter running ``dm_policy``/``group_policy`` ``"open"`` with an
    EMPTY allowlist must DENY at intake (SECURITY.md §2.6). ``"open"`` is not a fail-open
    to the external network: it only forwards when the operator explicitly opted into
    allow-all (``{PLATFORM}_ALLOW_ALL_USERS`` / ``GATEWAY_ALLOW_ALL_USERS``).

    Regression for the default-deny flip: an empty allowlist used to mean "respond to all".
    """
    from gateway.platforms.access_policy_mixin import OwnAccessPolicyMixin

    m = object.__new__(OwnAccessPolicyMixin)
    m.ALLOW_ALL_ENV_PREFIX = "WHATSAPP"
    m._dm_policy = "open"
    m._group_policy = "open"
    m._allow_from = set()
    m._group_allow_from = set()
    # No allow-all opt-in → empty allowlist denies both DM and group traffic at intake.
    m._open_dm_opted_in = lambda: False
    assert m._is_dm_allowed("anyone") is False
    assert m._is_group_allowed("any-group") is False
    # Explicit allow-all opt-in opens the channel (allow_all_users: True).
    m._open_dm_opted_in = lambda: True
    assert m._is_dm_allowed("anyone") is True
    assert m._is_group_allowed("any-group") is True


def test_whatsapp_cloud_empty_allowlist_resolves_allowlist_deny(monkeypatch):
    """WhatsApp Cloud with no ``allow_from`` configured resolves ``dm_policy`` to
    ``"allowlist"`` (deny on empty) rather than ``"open"``; an inbound DM is rejected at
    intake. This is the default-deny flip for the Cloud adapter's resolved default."""
    _clear_auth_env(monkeypatch)
    import importlib

    try:
        module = importlib.import_module("plugins.platforms.whatsapp_cloud.adapter")
    except Exception:  # pragma: no cover - optional adapter deps
        pytest.skip("whatsapp_cloud adapter not importable in this environment")
    adapter_cls = getattr(module, "WhatsAppCloudAdapter", None)
    if adapter_cls is None:  # pragma: no cover
        pytest.skip("WhatsAppCloudAdapter unavailable")

    # No allowlist configured → default resolves to "allowlist" → DM intake denies.
    adapter = adapter_cls(PlatformConfig(enabled=True, extra={}))
    assert adapter._dm_policy == "allowlist"
    assert adapter._allow_from == set()
    assert adapter._should_process_message(
        {"chatId": "15551234567", "senderId": "15551234567", "isGroup": False, "body": "hi"}
    ) is False

    # With an allowlist configured it is still enforced (positive control).
    adapter_cfg = adapter_cls(
        PlatformConfig(enabled=True, extra={"allow_from": ["15551234567"]})
    )
    assert adapter_cfg._dm_policy == "allowlist"
    assert adapter_cfg._should_process_message(
        {"chatId": "15551234567", "senderId": "15551234567", "isGroup": False, "body": "hi"}
    ) is True
