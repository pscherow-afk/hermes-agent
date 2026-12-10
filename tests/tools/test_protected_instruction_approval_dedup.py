"""Audit regression: parallel byte-identical protected-instruction approvals.

Pattern A from OpenClaw (2026.12.3): parallel byte-identical approval requests
must NOT collapse into one lease that a single "allow-once" authorizes for all.

The protected-instruction write gate
(``tools/file_tools_write_guards.py::_request_protected_instruction_approval``)
routes through ``tools/approval_gateway_wait._await_gateway_decision``, which
coalesces identical concurrent requests (same owner, identity, pattern_keys,
answerers) onto a single leader entry. This test proves the coalescing is
scope-safe:

* a single "once" resolves ONLY the leader's execution;
* every coalesced follower re-prompts for its OWN "once"
  (``_await_coalesced_leader`` returns ``None`` on ``choice == "once"``);
* the gate never offers ``session``/``always`` (``allow_permanent=False``,
  ``allow_session=False``), so a follower can never inherit a broader grant.

Net result: N parallel byte-identical writes each require their own approval.
One "allow-once" authorizes exactly one execution — the OpenClaw leak does not
exist here.
"""

from __future__ import annotations

import threading
import time
from contextvars import ContextVar
from typing import cast

import pytest

import approval.gate as approval_module
from approval import context as approval_context
from approval import gateway_wait as _wait
from approval.notify_lease import NotifyLease, _current as _lease_ctx, acquire

# The module declares the lease contextvar with a None default, which narrows the
# checker's inferred type to ContextVar[None]; at runtime it carries NotifyLease.
_lease_cv: ContextVar[NotifyLease | None] = cast("ContextVar[NotifyLease | None]", _lease_ctx)

SESSION_KEY = "audit-protected-instruction-dedup"


def _build_approval_data(target: str = "AGENTS.md") -> dict:
    """Mirror the payload the protected-instruction gate hands to the gateway wait.

    See tools/file_tools_write_guards.py::_request_protected_instruction_approval
    (the ``approval_data`` dict, lines ~303-309).
    """
    display = f"<write to {target}>"
    return {
        "command": display,
        "pattern_key": "protected_instruction_file",
        "pattern_keys": ["protected_instruction_file"],
        "description": f"Write to protected agent-instruction file(s): {target}.",
        "allow_permanent": False,
        "allow_session": False,
    }


@pytest.fixture
def _harness(monkeypatch):
    monkeypatch.setattr(approval_context, "_get_approval_mode", lambda: "manual")
    # Deterministic surface; avoid loading plugin_session / firing lifecycle hooks.
    monkeypatch.setattr(approval_context, "gateway_approval_surface", lambda: "gateway")
    monkeypatch.setattr(approval_context, "_fire_approval_hook", lambda *a, **k: None)
    monkeypatch.setattr("approval.human_input_hooks._fire", lambda *a, **k: None)
    approval_module._gateway_queues.pop(SESSION_KEY, None)
    yield
    approval_module._gateway_queues.pop(SESSION_KEY, None)
    approval_module.register_gateway_notify(SESSION_KEY, None)


def _drain_resolver(session_key, prompts, resolved, lock, total, stop):
    """Resolve every pending leader with "once" until *total* approvals granted."""
    deadline = time.monotonic() + 30
    while len(resolved) < total and time.monotonic() < deadline and not stop.is_set():
        with lock:
            pending = [r for r in prompts if r not in resolved]
        for rid in pending:
            approval_module.resolve_gateway_approval(session_key, "once", request_id=rid)
            resolved.add(rid)
        if len(resolved) < total:
            time.sleep(0.01)


def test_parallel_identical_protected_write_each_requires_own_approval(_harness):
    """N concurrent byte-identical writes -> N distinct approval prompts.

    The discriminating assertion against the OpenClaw leak: if one "allow-once"
    authorized every coalesced identical call, we would see a single prompt and
    all N calls returning approved. Instead each call is prompted for its own
    approval, so the prompt count equals N.
    """
    N = 6
    prompts: list[str] = []
    lock = threading.Lock()
    resolved: set[str] = set()
    stop = threading.Event()
    prompt_event = threading.Event()

    def notify_cb(data):
        with lock:
            prompts.append(data.get("request_id"))
        prompt_event.set()

    approval_module.register_gateway_notify(SESSION_KEY, notify_cb)

    lease = acquire(SESSION_KEY)
    try:
        results = [None] * N

        def worker(i):
            token = _lease_cv.set(lease)
            try:
                results[i] = _wait._await_gateway_decision(
                    SESSION_KEY, lease.notify, _build_approval_data(), surface="gateway"
                )
            finally:
                _lease_cv.reset(token)

        threads = [threading.Thread(target=worker, args=(i,), name=f"worker-{i}") for i in range(N)]

        resolver = threading.Thread(
            target=_drain_resolver,
            args=(SESSION_KEY, prompts, resolved, lock, N, stop),
            name="resolver",
        )
        resolver.start()
        for t in threads:
            t.start()
        for t in threads:
            t.join(timeout=30)
        stop.set()
        resolver.join(timeout=5)

        assert all(
            r is not None and r.get("resolved") and r.get("choice") in ("once", "session", "always")
            for r in results
        ), f"not every call returned an approval: {results}"

        assert len(prompts) == N, (
            f"expected {N} distinct approval prompts (one per execution); "
            f"a single allow-once must not authorize multiple identical writes. "
            f"got {len(prompts)} prompts: {prompts}"
        )
    finally:
        lease.release()


def test_single_allow_once_does_not_authorize_coalesced_followers(_harness):
    """A single "once" must NOT push the coalesced followers through.

    Resolves ONLY the one coalesced leader with "once" and asserts the other
    workers stay blocked and are re-prompted for their own approval — the exact
    OpenClaw scope-leak property, checked directly.
    """
    prompts: list[str] = []
    lock = threading.Lock()
    first_prompt = threading.Event()

    def notify_cb(data):
        with lock:
            prompts.append(data.get("request_id"))
        first_prompt.set()

    approval_module.register_gateway_notify(SESSION_KEY, notify_cb)

    lease = acquire(SESSION_KEY)
    try:
        results = [None] * 3

        def worker(i):
            token = _lease_cv.set(lease)
            try:
                results[i] = _wait._await_gateway_decision(
                    SESSION_KEY, lease.notify, _build_approval_data(), surface="gateway"
                )
            finally:
                _lease_cv.reset(token)

        threads = [threading.Thread(target=worker, args=(i,), name=f"worker-{i}") for i in range(3)]
        for t in threads:
            t.start()

        assert first_prompt.wait(timeout=30), "leader prompt never appeared"

        # Resolve ONLY the single coalesced leader with "once".
        with lock:
            leader_rid = prompts[0]
        approval_module.resolve_gateway_approval(SESSION_KEY, "once", request_id=leader_rid)

        # Exactly one worker (the leader — whichever thread won the race to
        # enqueue) may proceed on that single "once"; the coalesced followers
        # must stay blocked and re-prompt. Which thread is the leader is
        # nondeterministic, so assert on counts, not on a fixed index.
        deadline = time.monotonic() + 2
        while time.monotonic() < deadline and sum(1 for r in results if r is not None) < 1:
            time.sleep(0.01)
        approved = [r for r in results if r is not None]
        assert len(approved) == 1, (
            f"a single allow-once authorized {len(approved)} workers "
            f"(scope leak): {results}"
        )
        assert approved[0].get("choice") in ("once", "session", "always")

        blocked = [i for i, r in enumerate(results) if r is None]
        assert len(blocked) == 2, (
            f"expected exactly 2 followers still blocked after one allow-once, "
            f"got {len(blocked)} blocked: {results}"
        )

        # Each follower must have been re-prompted for its own approval.
        with lock:
            n_prompts = len(prompts)
        assert n_prompts >= 2, f"followers were not re-prompted (prompts={n_prompts})"

        # Resolve the rest so the threads can finish cleanly.
        resolved: set[str] = {leader_rid}
        stop = threading.Event()
        resolver = threading.Thread(
            target=_drain_resolver,
            args=(SESSION_KEY, prompts, resolved, lock, 3, stop),
            name="resolver",
        )
        resolver.start()
        for t in threads:
            t.join(timeout=30)
        stop.set()
        resolver.join(timeout=5)

        assert all(r is not None and r.get("choice") in ("once", "session", "always") for r in results)
    finally:
        lease.release()
