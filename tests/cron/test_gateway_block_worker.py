"""A supervised-gateway worker (kanban/twins) must never be able to stop the gateway.

Incident 2026-12-05: a worker found a formulation the shell-splice guard missed and SIGTERM'd
the supervised gateway. ``gateway_lifecycle_block`` is the hardline, non-bypassable gate that runs
for every terminal call made from inside the supervised gateway; this proves it refuses every
gateway-stop formulation, regardless of spelling.
"""
import os
from unittest import mock

import pytest

from gateway import systemd_scope
from tools import terminal_tool_guards as ttg

GATEWAY_PID = os.getpid()


@pytest.mark.parametrize("command", [
    "hermes gateway stop",
    "hermes gateway restart",
    "hermes gateway kill",
    "systemctl --user kill hermes-gateway.service",
    "systemctl kill hermes-gateway",
    "kill $(systemctl show --value -p MainPID hermes-gateway.service)",
    "PID=$(systemctl show --value -p MainPID hermes-gateway.service); kill $PID",
    "pkill -f '[h]ermes-gateway'",
    "pkill -f '[g]ateway'",
    "pkill -f hermes",
    "kill $(pgrep -f hermes-gateway)",
    "kill $(pgrep -f ai.hermes.gateway)",
    "python -c \"import os; os.kill(%d, 15)\"" % GATEWAY_PID,
    "python3 -c 'import os, signal; os.kill(%d, signal.SIGTERM)'" % GATEWAY_PID,
])
def test_worker_cannot_stop_gateway(command):
    with mock.patch.object(systemd_scope, "_is_supervised_gateway_process", lambda: True):
        blocked = ttg.gateway_lifecycle_block(
            command=command, env=None, env_type="local",
            cwd="/tmp", workdir=None, session_key="worker-session",
        )
        assert blocked is not None, f"worker must be blocked from: {command!r}"
        assert "gateway" in blocked.lower()


def test_non_supervised_process_is_not_blocked():
    # A foreground `hermes gateway run` (unsupervised) must still reach lifecycle commands;
    # the gate only applies inside the supervised gateway.
    with mock.patch.object(systemd_scope, "_is_supervised_gateway_process", lambda: False):
        blocked = ttg.gateway_lifecycle_block(
            command="hermes gateway stop", env=None, env_type="local",
            cwd="/tmp", workdir=None, session_key="x",
        )
        assert blocked is None
