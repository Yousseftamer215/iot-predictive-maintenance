"""
Offline check of the alert rules on the simulated live fleet (machines the model has never seen).
Uses the same feature, model and alert code as the stream, and compares several rule settings.

    .\\.venv\\Scripts\\python.exe spark\\evaluate_alerts.py      (needs: pip install pymongo confluent-kafka)
"""
import os
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
os.environ.setdefault("SPARK_LOCAL_HOSTNAME", "localhost")
os.environ["PYSPARK_PYTHON"] = os.environ["PYSPARK_DRIVER_PYTHON"] = sys.executable
os.environ["MODELS_DIR"] = str(ROOT / "models")
sys.path[:0] = [str(ROOT), str(ROOT / "producer")]

import pandas as pd

import alerts
import producer
import streaming_job as job
from features import add_features, empty_state

DAYS = int(sys.argv[1]) if len(sys.argv) > 1 else 365

fleet = producer.simulate(days=DAYS)
fleet["sent_at"] = 0.0
feats = pd.concat([add_features(g, empty_state(), job.META["medians"])[0] for _, g in fleet.groupby("machine_id")])
spark = job.make_spark()
spark.sparkContext.setLogLevel("ERROR")
feats["failure_type"] = feats["failure_type"].astype(object).where(feats["failure_type"].notna(), None)
scorer, size = job.Scorer(), 25_000                          # small chunks, like the stream
scored = pd.concat([scorer(spark.createDataFrame(feats[job.FEATURE_COLS].iloc[i:i + size], job.FEATURE_SCHEMA))
                    for i in range(0, len(feats), size)]).sort_values("timestamp")
records = {m: g.to_dict("records") for m, g in scored.groupby("machine_id")}
print(f"{len(scored):,} readings, {scored['machine_id'].nunique()} machines, {int(scored['failure'].sum())} failures")

rows = []
for open_at, open_after in [(0.5, 1), (0.5, 2), (0.5, 3), (0.7, 1), (0.7, 2), (0.9, 1), (0.9, 2)]:
    alerts.OPEN_AT, alerts.OPEN_AFTER = open_at, open_after
    failures, closed = [], {}
    for recs in records.values():
        tracker = alerts.new_machine()
        for r in recs:
            for kind, d in alerts.step(tracker, r):
                if kind == "failure":
                    failures.append(dict(d))
                elif d["status"] != "open":
                    closed[d["_id"]] = d["status"]
    f = pd.DataFrame(failures)
    caught = f[f["caught"]]
    rows.append({"open_at": open_at, "after": open_after, "failures": len(f), "caught_%": 100 * len(caught) / len(f),
                 "median_lead_h": caught["lead_hours"].median(), "alerts": len(closed),
                 "false_alerts_%": 100 * sum(s == "cleared" for s in closed.values()) / len(closed),
                 "right_mode_%": 100 * (caught["predicted_mode"] == caught["failure_type"]).mean()})
print(pd.DataFrame(rows).round(1).to_string(index=False))
spark.stop()
