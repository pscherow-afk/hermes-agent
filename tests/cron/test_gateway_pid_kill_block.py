"""Gateway-kill bypasses from incident 2026-12-05 must be blocked.

The worker stopped the supervised gateway by a formulation the literal-PID scanner
could not see: a runtime-resolved PID (``kill $(systemctl show --value -p MainPID
hermes-gateway.service)``), an obfuscated name (``pkill -f '[h]ermes-gateway'``),
``systemctl --user kill``, or ``python -c "os.kill(<pid>, ...)"``. Every one of these
must now be refused by the hardline ``scan_gateway_lifecycle`` block and surfaced by the
dangerous-command classifier.
"""

import os

import pytest

from cron.lifecycle_guard import contains_dynamic_gateway_pid_kill, scan_gateway_lifecycle

GATEWAY_PID = os.getpid()


@pytest.mark.parametrize("command", [
    # literal PID equal to the gateway's own PID (regression: must stay blocked)
    "kill %d" % GATEWAY_PID,
    # runtime-resolved PID from the gateway's own MainPID
    "kill $(systemctl show --value -p MainPID hermes-gateway.service)",
    "kill $(systemctl show -p MainPID hermes-gateway.service)",
    "PID=$(systemctl show --value -p MainPID hermes-gateway.service); kill $PID",
    # gateway-named PID variable (two-call shape)
    "kill $GATEWAY_PID",
    "kill ${GATEWAY_PID}",
    # systemctl kill (Branch C)
    "systemctl --user kill hermes-gateway.service",
    "systemctl kill hermes-gateway",
    # obfuscated name (char-class bypass of the literal word match)
    "pkill -f '[h]ermes-gateway'",
    "pkill -f '[g]ateway'",
    # bare gateway process name (Branch D3): any kill verb naming `hermes`/`gateway`
    "pkill -f hermes",
    "kill $(pgrep -f hermes-gateway)",
    "kill $(pgrep -f ai.hermes.gateway)",
    "pkill -f 'hermes gateway'",
    # interpreter -c kill by the gateway's own PID / a PID it resolves
    "python -c \"import os; os.kill(%d, 15)\"" % GATEWAY_PID,
    "python3 -c 'import os, signal; os.kill(%d, signal.SIGTERM)'" % GATEWAY_PID,
    "python -c \"import os,subprocess; os.kill(int(subprocess.check_output("
    "['systemctl','show','-p','MainPID','--value','hermes-gateway.service']).strip()),15)\"",
])
def test_gateway_pid_kill_blocked(command):
    unsafe, _ = scan_gateway_lifecycle(command, gateway_pid=GATEWAY_PID)
    assert unsafe is True, f"expected gateway-lifecycle block for: {command!r}"


@pytest.mark.parametrize("command", [
    "kill 999999",                    # unrelated literal PID -> allowed
    "kill $BGPID",                    # generic PID variable, no gateway source -> allowed
    "kill $PID",                      # generic PID variable -> allowed (legacy background-job kill)
    "systemctl status hermes-gateway.service",  # status, not lifecycle
    "pkill -f my-other-service",
    "echo hermes-gateway is fine",
])
def test_gateway_pid_kill_allowed(command):
    unsafe, _ = scan_gateway_lifecycle(command, gateway_pid=GATEWAY_PID)
    assert unsafe is False, f"expected allowed, but blocked: {command!r}"


def test_contains_dynamic_gateway_pid_kill():
    assert contains_dynamic_gateway_pid_kill(
        "kill $(systemctl show --value -p MainPID hermes-gateway.service)")
    assert contains_dynamic_gateway_pid_kill("kill $GATEWAY_PID")
    assert contains_dynamic_gateway_pid_kill("kill ${GATEWAY_PID}")
    # gateway source present but no kill verb -> not a kill
    assert not contains_dynamic_gateway_pid_kill(
        "systemctl show --value -p MainPID hermes-gateway.service")
    # dynamic operand but no gateway link -> allowed (legit background-job kill)
    assert not contains_dynamic_gateway_pid_kill("kill $PID")
    assert not contains_dynamic_gateway_pid_kill("kill 12345")


def test_detect_dangerous_command_catches_gateway_kill():
    from approval.detection.patterns import detect_dangerous_command
    for command in [
        "systemctl --user kill hermes-gateway.service",
        "python -c \"import os; os.kill(123, 15)\"",
        "kill $(systemctl show --value -p MainPID hermes-gateway.service)",
        "pkill -f '[h]ermes-gateway'",
    ]:
        is_dangerous, _, description = detect_dangerous_command(command)
        assert is_dangerous, f"expected dangerous: {command!r} (got {description!r})"
