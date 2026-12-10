"""
Streaming version of the Phase 1 feature pipeline (phase1.ipynb, section 3).

Phase 1 computed the features with Spark window functions over the whole history.
A stream only ever sees the newest readings, so here each machine carries a small
state (its last 24 readings) and the same features are computed row by row.

tests/test_features.py checks the result against the features Phase 1 wrote to disk.
"""
import json

import numpy as np
import pandas as pd

SENSORS = ["temperature", "vibration", "pressure", "rpm", "voltage", "current",
           "lubricant_level", "ambient_temp", "humidity", "operating_load"]
ROLL_SENSORS = SENSORS[:7]          # the sensors that get rolling / lag features
STATIC = ["machine_id", "machine_type", "manufacturer", "site"]
SPIKE_THR = 0.8                     # Phase 1 rule: > 80 % away from the previous 6 readings
N_RAW, N_HIST = 6, 24               # readings kept for the spike rule / rolling windows

ROLL_FEATURES = [f"{s}_{f}" for s in ROLL_SENSORS
                 for f in ("mean_6h", "std_6h", "mean_24h", "std_24h", "delta_24h")]
NUM_FEATURES = (["machine_age_years", "pm_interval_hours", "error_count", "hours_since_maintenance",
                 "failure_count_to_date"] + SENSORS + ROLL_FEATURES +
                ["errors_6h", "errors_24h", "wear_ratio", "prev_maintenance_count", "hour", "day_of_week"])

_NR, _NS = len(ROLL_SENSORS), len(SENSORS)


def empty_state() -> dict:
    return {"last_ts": -1,                              # epoch ms of the newest reading processed
            "raw": np.empty((0, _NS)),                  # last 6 readings as received
            "hist": np.empty((0, _NR)),                 # last 24 cleaned readings
            "errors": np.empty(0),                      # last 23 error counts
            "last_valid": np.full(_NS, np.nan)}         # for forward-fill


def _std(window: np.ndarray) -> np.ndarray:
    return window.std(axis=0, ddof=1) if len(window) > 1 else np.zeros(_NR)


def add_features(rows: pd.DataFrame, state: dict, medians: dict):
    """Compute the features for new readings of ONE machine.

    Returns (DataFrame with the input columns + features, updated state).
    Readings that are duplicated or older than the state are dropped.
    """
    rows = rows.sort_values("timestamp", kind="stable")
    ts_ms = rows["timestamp"].to_numpy("datetime64[ms]").astype("int64")
    previous = np.concatenate([[state["last_ts"]], np.maximum.accumulate(ts_ms)[:-1]])
    rows = rows[ts_ms > np.maximum(previous, state["last_ts"])].reset_index(drop=True)
    if rows.empty:
        return rows, state

    raw, hist, errors = state["raw"], state["hist"], state["errors"]
    last_valid = state["last_valid"].copy()
    median = np.array([medians[rows["machine_type"].iloc[0]][s] for s in SENSORS])
    values = rows[SENSORS].to_numpy("float64")
    error_values = rows["error_count"].to_numpy("float64")
    cleaned = np.empty_like(values)
    rolled = np.empty((len(rows), _NR, 5))
    err_sums = np.empty((len(rows), 2))

    for i, value in enumerate(values):
        # 1. spike rule: compare with the mean of the previous 6 raw readings
        n_ok = (~np.isnan(raw)).sum(axis=0)
        with np.errstate(divide="ignore", invalid="ignore"):
            mean6 = np.nansum(raw, axis=0) / n_ok
            spike = np.abs(value / mean6 - 1) > SPIKE_THR
        spike &= mean6 != 0
        raw = np.vstack([raw, value])[-N_RAW:]

        # 2. forward-fill, then the machine-type median if nothing valid was seen yet
        ok = ~np.isnan(value) & ~spike
        last_valid[ok] = value[ok]
        cleaned[i] = np.where(np.isnan(last_valid), median, last_valid)

        # 3. rolling windows and the change over 24 h
        current = cleaned[i, :_NR]
        window = np.vstack([hist, current])
        w6, w24 = window[-6:], window[-24:]
        delta = current - hist[-24] if len(hist) >= 24 else np.zeros(_NR)
        rolled[i] = np.stack([w6.mean(0), _std(w6), w24.mean(0), _std(w24), delta], axis=1)
        hist = window[-N_HIST:]

        err_window = np.append(errors, error_values[i])
        err_sums[i] = err_window[-6:].sum(), err_window[-24:].sum()
        errors = err_window[-(N_HIST - 1):]

    out = rows.copy()
    out[SENSORS] = cleaned
    new = pd.DataFrame(rolled.reshape(len(rows), -1), columns=ROLL_FEATURES)
    new["errors_6h"], new["errors_24h"] = err_sums[:, 0], err_sums[:, 1]
    new["wear_ratio"] = rows["hours_since_maintenance"] / rows["pm_interval_hours"]
    new["prev_maintenance_count"] = rows["maintenance_count"] - rows["maintenance_event"]
    new["hour"] = rows["timestamp"].dt.hour
    new["day_of_week"] = (rows["timestamp"].dt.dayofweek + 1) % 7 + 1      # Spark: Sunday = 1
    out = pd.concat([out, new], axis=1)
    out[NUM_FEATURES] = out[NUM_FEATURES].astype("float64")

    last_ts = int(rows["timestamp"].to_numpy("datetime64[ms]").astype("int64")[-1])
    return out, {"last_ts": last_ts, "raw": raw, "hist": hist, "errors": errors, "last_valid": last_valid}


# ---- Spark's state store keeps the state as one JSON string ------------------------------------
# (array<double> state columns crash the Python worker with Spark 4.3 + PyArrow 26)
STATE_SCHEMA = "state string"


def pack_state(s: dict) -> tuple:
    return (json.dumps({k: v if k == "last_ts" else v.tolist() for k, v in s.items()}),)


def unpack_state(t: tuple) -> dict:
    s = json.loads(t[0])
    return {"last_ts": s["last_ts"], "raw": np.array(s["raw"]).reshape(-1, _NS),
            "hist": np.array(s["hist"]).reshape(-1, _NR), "errors": np.array(s["errors"], dtype="float64"),
            "last_valid": np.array(s["last_valid"])}
