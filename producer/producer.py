"""
IoT data source: a live fleet of machines that sends its sensor readings to Kafka.

It reuses the Phase 1 simulator (generate_data.py) with a different random seed and a later
start date, so the model is scored on machines it has never seen. One simulated hour is sent
every SECONDS_PER_HOUR seconds. The first WARMUP_HOURS are sent at once, because the features
need 24 h of history before the dashboard is meaningful.
"""
import json
import os
import time

import numpy as np
import pandas as pd
from confluent_kafka import Consumer, Producer, TopicPartition

import generate_data

BOOTSTRAP = os.environ.get("KAFKA_BOOTSTRAP", "kafka:9092")
TOPIC = os.environ.get("KAFKA_TOPIC", "sensor-readings")
MACHINES = int(os.environ.get("MACHINES", "60"))
SECONDS_PER_HOUR = float(os.environ.get("SECONDS_PER_HOUR", "2"))
WARMUP_HOURS = int(os.environ.get("WARMUP_HOURS", "72"))
DAYS = int(os.environ.get("DAYS", "365"))
SEED = int(os.environ.get("SEED", "2026"))
START = "2026-01-05T00:00:00"        # a Monday, like the Phase 1 start: keeps the weekly load pattern aligned


def simulate(machines=MACHINES, days=DAYS, seed=SEED) -> pd.DataFrame:
    generate_data.START = np.datetime64(START)
    generate_data.HOURS = 24 * days
    df = generate_data.simulate_chunk(np.random.default_rng(seed), first_id=90_000, n=machines)
    # the label looks into the future: a real machine could not send it
    return df.drop(columns="failure_within_24h").sort_values("timestamp", kind="stable")


def to_messages(rows: pd.DataFrame) -> list[tuple[str, str]]:
    """(key, JSON value) per reading. Missing sensor values become null."""
    rows = rows.assign(timestamp=rows["timestamp"].dt.strftime("%Y-%m-%dT%H:%M:%SZ"), sent_at=time.time())
    records = rows.astype(object).where(rows.notna(), None).to_dict("records")
    return [(r["machine_id"], json.dumps(r)) for r in records]


def last_sent() -> pd.Timestamp | None:
    """Newest timestamp already in the topic, so that a restarted producer continues from there."""
    consumer = Consumer({"bootstrap.servers": BOOTSTRAP, "group.id": "producer-resume", "enable.auto.commit": False})
    newest = None
    try:
        for p in consumer.list_topics(TOPIC, timeout=30).topics[TOPIC].partitions:
            tp = TopicPartition(TOPIC, p)
            low, high = consumer.get_watermark_offsets(tp, timeout=30)
            if high > low:
                consumer.assign([TopicPartition(TOPIC, p, high - 1)])
                msg = consumer.poll(30)
                if msg and not msg.error():
                    ts = pd.Timestamp(json.loads(msg.value())["timestamp"]).tz_localize(None)
                    newest = ts if newest is None else max(newest, ts)
    finally:
        consumer.close()
    return newest


def main():
    print(f"simulating {MACHINES} machines for {DAYS} days ...", flush=True)
    df = simulate()
    producer = Producer({"bootstrap.servers": BOOTSTRAP, "linger.ms": 50, "enable.idempotence": True})

    def send(rows):
        for key, value in to_messages(rows):
            producer.produce(TOPIC, key=key, value=value)     # same key = same partition = in order
            producer.poll(0)
        if producer.flush(60):
            raise RuntimeError("Kafka did not confirm all messages")

    resume = last_sent()
    if resume is not None:
        # send the last hour again in case it was cut off; Spark drops duplicates
        df = df[df["timestamp"] >= resume]
        print(f"topic already has data, continuing from {resume}", flush=True)
    else:
        warmup_end = pd.Timestamp(START) + pd.Timedelta(hours=WARMUP_HOURS)
        send(df[df["timestamp"] < warmup_end])
        print(f"sent {WARMUP_HOURS} h of history", flush=True)
        df = df[df["timestamp"] >= warmup_end]

    for hour, rows in df.groupby("timestamp"):
        began = time.time()
        send(rows)
        print(f"{hour}  sent {len(rows)} readings", flush=True)
        time.sleep(max(0.0, SECONDS_PER_HOUR - (time.time() - began)))
    print("simulation finished", flush=True)


if __name__ == "__main__":
    main()
