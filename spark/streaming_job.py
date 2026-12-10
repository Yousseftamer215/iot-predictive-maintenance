"""
Kafka -> Spark Structured Streaming -> MLlib -> MongoDB

  1. Spark Kafka consumer   reads JSON sensor messages from the topic
  2. Spark Streaming        cleans them and computes the Phase 1 features (state per machine)
  3. MLlib                  Phase 1 PipelineModel = failure risk, second model = failure mode
  4. MongoDB                readings, machine status, alerts, failures and batch statistics
"""
import json
import os
import time
from datetime import datetime, timezone

import numpy as np
import pandas as pd
from pymongo import ASCENDING, DESCENDING, MongoClient, ReplaceOne
from pyspark.ml import PipelineModel
from pyspark.ml.classification import LogisticRegressionModel
from pyspark.ml.functions import vector_to_array
from pyspark.sql import SparkSession, functions as F

import alerts
from features import (NUM_FEATURES, ROLL_SENSORS, SENSORS, STATE_SCHEMA, STATIC, add_features,
                      empty_state, pack_state, unpack_state)

MODELS = os.environ.get("MODELS_DIR", "/app/models")
META = json.load(open(f"{MODELS}/phase2_metadata.json"))

MESSAGE_SCHEMA = ", ".join(
    ["machine_id string", "timestamp timestamp", "machine_type string", "manufacturer string", "site string",
     "machine_age_years double", "pm_interval_hours int"] + [f"{s} double" for s in SENSORS] +
    ["error_count int", "hours_since_maintenance int", "maintenance_count int", "maintenance_event int",
     "failure_count_to_date int", "failure int", "failure_type string", "sent_at double"])
PASSTHROUGH = ["failure", "failure_type", "sent_at"]
FEATURE_SCHEMA = ", ".join([f"{c} string" for c in STATIC] + ["timestamp timestamp"] +
                           [f"{c} double" for c in NUM_FEATURES] +
                           ["failure int", "failure_type string", "sent_at double"])
FEATURE_COLS = STATIC + ["timestamp"] + NUM_FEATURES + PASSTHROUGH


def update_machine(key, frames, state):
    """Called by Spark once per machine and micro-batch."""
    rows = pd.concat(list(frames), ignore_index=True)
    current = unpack_state(state.get) if state.exists else empty_state()
    out, current = add_features(rows, current, META["medians"])
    state.update(pack_state(current))
    if not out.empty:
        yield out[FEATURE_COLS]


class Scorer:
    """Applies both MLlib models and explains each score."""

    def __init__(self):
        self.risk_model = PipelineModel.load(f"{MODELS}/spark_best_pipeline")
        self.mode_model = LogisticRegressionModel.load(f"{MODELS}/failure_mode_model")
        # For a linear model on standardised inputs, coefficient x value is the exact contribution
        # of a feature to the log-odds. Measured against a healthy machine of the same type and
        # summed per sensor, it says WHY a machine was flagged.
        self.reference = {t: np.array(v) for t, v in META["healthy_reference"].items()}
        self.coef = self.risk_model.stages[-1].coefficients.toArray()
        self.sensor_idx = {s: [i for i, f in enumerate(NUM_FEATURES) if f.startswith(s)] for s in ROLL_SENSORS}
        self.sensor_idx["error codes"] = [i for i, f in enumerate(NUM_FEATURES) if f.startswith("error")]
        self.sensor_idx["wear since service"] = [NUM_FEATURES.index(f) for f in ("hours_since_maintenance", "wear_ratio")]

    def __call__(self, df) -> pd.DataFrame:
        scored = self.mode_model.transform(self.risk_model.transform(df))
        pdf = scored.select(*STATIC, "timestamp", *SENSORS, "wear_ratio", "hours_since_maintenance",
                            "machine_age_years", *PASSTHROUGH,
                            vector_to_array("probability")[1].alias("risk"),
                            vector_to_array("mode_prob").alias("mode_prob"),
                            vector_to_array("features").alias("features")).toPandas()
        if pdf.empty:
            return pdf
        modes = np.stack(pdf.pop("mode_prob"))
        pdf["failure_mode"] = [META["modes"][i] for i in modes.argmax(axis=1)]
        pdf["mode_confidence"] = modes.max(axis=1)
        contributions = (np.stack(pdf.pop("features")) - np.stack(pdf["machine_type"].map(self.reference))) * self.coef
        names = list(self.sensor_idx)
        per_sensor = np.stack([contributions[:, idx].sum(axis=1) for idx in self.sensor_idx.values()], axis=1)
        pdf["drivers"] = [[{"sensor": names[j], "contribution": float(row[j])}
                           for j in row.argsort()[::-1][:3] if row[j] > 0] for row in per_sensor]
        return pdf.sort_values(["timestamp", "machine_id"])


class MongoSink:
    """Every document has a deterministic _id, so a batch that Spark replays after a
    crash overwrites its own documents instead of duplicating them."""

    def __init__(self, db):
        self.db = db
        db.readings.create_index([("machine_id", ASCENDING), ("timestamp", DESCENDING)])
        db.readings.create_index([("timestamp", DESCENDING)])
        db.alerts.create_index([("status", ASCENDING), ("opened_at", DESCENDING)])
        db.failures.create_index([("timestamp", DESCENDING)])
        self.machines = {m["_id"]: m for m in db.machines.find()}        # resume after a restart

    def write(self, pdf: pd.DataFrame, batch_id: int, started: float):
        readings, alert_docs, failure_docs, touched = [], {}, {}, set()
        for r in pdf.to_dict("records"):
            r["timestamp"] = r["timestamp"].to_pydatetime()
            r["failure"] = int(r["failure"])
            mid, sent_at = r["machine_id"], r.pop("sent_at")
            readings.append({"_id": f"{mid}|{r['timestamp']:%Y%m%d%H}",
                             **{k: v for k, v in r.items() if k not in ("drivers", "manufacturer")}})
            m = self.machines.setdefault(mid, {"_id": mid, "tracker": alerts.new_machine()})
            if "timestamp" in m and r["timestamp"] <= m["timestamp"]:
                continue                                                  # replayed batch
            for kind, doc in alerts.step(m["tracker"], r):
                (alert_docs if kind == "alert" else failure_docs)[doc["_id"]] = dict(doc)
            m |= {k: v for k, v in r.items() if k not in ("failure", "failure_type")}
            touched.add(mid)

        # machine status goes last: it marks the batch as applied
        for coll, docs in [("readings", readings), ("alerts", alert_docs.values()),
                           ("failures", failure_docs.values()),
                           ("machines", [self.machines[i] for i in touched])]:
            ops = [ReplaceOne({"_id": d["_id"]}, d, upsert=True) for d in docs]
            if ops:
                self.db[coll].bulk_write(ops, ordered=False)
        now = time.time()
        stats = {"_id": batch_id, "finished_at": datetime.now(timezone.utc), "rows": len(readings),
                 "seconds": now - started,
                 "latency_s": float(now - pdf["sent_at"].max()) if len(pdf) else None}
        self.db.batches.replace_one({"_id": batch_id}, stats, upsert=True)
        print(f"batch {batch_id}: {len(readings)} readings, {len(alert_docs)} alert updates, "
              f"{len(failure_docs)} failures, {stats['seconds']:.1f}s", flush=True)


def make_spark():
    return (SparkSession.builder.master(os.environ.get("SPARK_MASTER", "local[4]"))
            .appName("iot-predictive-maintenance-stream")
            .config("spark.sql.shuffle.partitions", "4")
            .config("spark.sql.session.timeZone", "UTC")
            .config("spark.sql.execution.arrow.pyspark.enabled", "true")
            .config("spark.ui.showConsoleProgress", "false")
            .getOrCreate())


def featurize(messages):
    return (messages.groupBy("machine_id")
            .applyInPandasWithState(update_machine, FEATURE_SCHEMA, STATE_SCHEMA, "append", "NoTimeout"))


def main():
    spark = make_spark()
    spark.sparkContext.setLogLevel("ERROR")
    scorer = Scorer()
    sink = MongoSink(MongoClient(os.environ.get("MONGO_URI", "mongodb://mongodb:27017"))["maintenance"])

    stream = (spark.readStream.format("kafka")
              .option("kafka.bootstrap.servers", os.environ.get("KAFKA_BOOTSTRAP", "kafka:9092"))
              .option("subscribe", os.environ.get("KAFKA_TOPIC", "sensor-readings"))
              .option("startingOffsets", "earliest")
              .option("maxOffsetsPerTrigger", 6000)
              .load())
    messages = (stream.select(F.from_json(F.col("value").cast("string"), MESSAGE_SCHEMA).alias("m"))
                .select("m.*").filter("machine_id IS NOT NULL AND timestamp IS NOT NULL"))

    def process_batch(df, batch_id):
        started = time.time()
        sink.write(scorer(df), batch_id, started)

    (featurize(messages).writeStream.foreachBatch(process_batch)
     .option("checkpointLocation", os.environ.get("CHECKPOINT_DIR", "/checkpoints/stream"))
     .trigger(processingTime="2 seconds").start().awaitTermination())


if __name__ == "__main__":
    main()
