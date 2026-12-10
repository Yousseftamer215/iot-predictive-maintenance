"""
Turns hourly risk scores into maintenance alerts with a corrective action.

* An alert OPENS when the risk stays >= OPEN_AT for OPEN_AFTER readings in a row (one isolated
  high score is usually noise).
* It is CLOSED as "failed" if the machine breaks down, or as "cleared" when the risk stays
  below CLEAR_BELOW for CLEAR_AFTER readings in a row.
* A failure counts as "caught" only if an alert was already open at least one hour before it.

No Spark and no database in here, so the rules can be tested on their own.
"""
OPEN_AT, OPEN_AFTER = 0.5, 3             # chosen with evaluate_alerts.py
CLEAR_BELOW, CLEAR_AFTER = 0.3, 6

# The observed failure rate per risk band is measured in prepare_models.py
PRIORITIES = [(0.9, "P1", "Stop and inspect within 4 h"),
              (0.7, "P2", "Inspect within 8 h (this shift)"),
              (0.0, "P3", "Inspect within 24 h")]

ACTIONS = {
    "overheating": "Clean the cooling circuit and filters, check the fan and coolant flow, "
                   "and reduce the load until the temperature drops",
    "bearing_wear": "Lubricate the bearings, check shaft alignment, and replace the bearing "
                    "if vibration stays high",
    "pressure_leak": "Inspect seals, gaskets and valves, run a pressure test, and replace the leaking part",
    "electrical": "Check the supply voltage, terminals and connections, and test the motor insulation",
}


def priority(risk: float) -> tuple[str, str]:
    return next((p, deadline) for limit, p, deadline in PRIORITIES if risk >= limit)


def new_machine() -> dict:
    return {"high": 0, "low": 0, "alert": None}


def step(machine: dict, r: dict) -> list[tuple[str, dict]]:
    """Process one scored reading `r`. Updates `machine`, returns [(kind, document), ...]
    where kind is "alert" (opened, updated or closed) or "failure"."""
    out = []
    alert = machine["alert"]
    machine["high"] = machine["high"] + 1 if r["risk"] >= OPEN_AT else 0
    machine["low"] = machine["low"] + 1 if r["risk"] < CLEAR_BELOW else 0

    if r["failure"]:
        lead = (r["timestamp"] - alert["opened_at"]).total_seconds() / 3600 if alert else 0
        out.append(("failure", {"_id": f"{r['machine_id']}|{r['timestamp']:%Y%m%d%H}",
                                "machine_id": r["machine_id"], "machine_type": r["machine_type"],
                                "site": r["site"], "timestamp": r["timestamp"],
                                "failure_type": r["failure_type"], "caught": lead >= 1,
                                "lead_hours": lead if lead >= 1 else None,
                                "predicted_mode": alert["failure_mode"] if alert else None}))
        if alert:
            alert |= {"status": "failed", "closed_at": r["timestamp"]}
            out.append(("alert", alert))
        machine |= new_machine()                     # repaired: start again
        return out

    if alert is None and machine["high"] >= OPEN_AFTER:
        alert = machine["alert"] = {
            "_id": f"{r['machine_id']}|{r['timestamp']:%Y%m%d%H}", "machine_id": r["machine_id"],
            "machine_type": r["machine_type"], "site": r["site"], "manufacturer": r["manufacturer"],
            "status": "open", "opened_at": r["timestamp"], "closed_at": None, "peak_risk": 0.0}
    if alert is None:
        return out

    alert |= {"risk": r["risk"], "updated_at": r["timestamp"]}
    if r["risk"] >= alert["peak_risk"]:              # keep the diagnosis made at the highest risk
        p, deadline = priority(r["risk"])
        alert |= {"peak_risk": r["risk"], "priority": p, "deadline": deadline,
                  "failure_mode": r["failure_mode"], "mode_confidence": r["mode_confidence"],
                  "action": ACTIONS[r["failure_mode"]], "drivers": r["drivers"]}
    if machine["low"] >= CLEAR_AFTER:
        alert |= {"status": "cleared", "closed_at": r["timestamp"]}
        machine["alert"] = None
    out.append(("alert", alert))
    return out
