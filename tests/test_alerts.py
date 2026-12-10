"""Rules that open, close and judge alerts."""
import sys
from datetime import datetime, timedelta
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "spark"))
import alerts  # noqa: E402


def run(risks, fail_at=None):
    machine, log = alerts.new_machine(), []
    for h, risk in enumerate(risks):
        log += [(k, dict(d)) for k, d in alerts.step(machine, {
            "machine_id": "M1", "machine_type": "pump", "site": "Cairo", "manufacturer": "Generic",
            "timestamp": datetime(2026, 1, 5) + timedelta(hours=h), "risk": risk, "failure": int(h == fail_at),
            "failure_type": "overheating" if h == fail_at else None, "failure_mode": "overheating",
            "mode_confidence": 0.9, "drivers": []})]
    return machine, log


def test_single_spike_is_ignored():
    assert run([0.1, 0.95, 0.1, 0.1])[1] == []


def test_alert_opens_and_failure_is_caught():
    machine, log = run([0.1, 0.6, 0.8, 0.9, 0.95, 0.97], fail_at=5)
    failure = next(d for k, d in log if k == "failure")
    assert failure["caught"] and failure["lead_hours"] == 2
    assert log[-1][1]["status"] == "failed" and log[-1][1]["priority"] == "P1"
    assert machine["alert"] is None


def test_failure_without_alert_is_missed():
    _, log = run([0.1, 0.1, 0.2], fail_at=2)
    assert [k for k, _ in log] == ["failure"] and not log[0][1]["caught"]


def test_alert_clears_after_six_calm_readings():
    _, log = run([0.6, 0.6, 0.6] + [0.1] * 6)
    assert log[-1][1]["status"] == "cleared"
    assert run([0.6, 0.6, 0.6] + [0.1] * 5)[0]["alert"]["status"] == "open"
