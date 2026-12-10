# Demo script (about 7 minutes)

## Before class

1. Start Docker Desktop and wait until it says it is running.
2. In the project folder: `docker compose up -d` (the images must have been built at home: `docker compose build`).
3. Open http://localhost:8501 and wait until the numbers appear (about a minute).
4. For a clean start: `docker compose down -v`, then `docker compose up -d`.

## 1. The problem (30 s)

> "Machines break down without warning. In Phase 1 we trained a model that predicts a failure within the next 24 hours.
> In Phase 2 we run that model live on a stream of sensor data."

## 2. The pipeline is really running (2 min)

```powershell
docker compose ps
```
One container per box of the architecture figure.

```powershell
docker compose exec kafka /opt/kafka/bin/kafka-console-consumer.sh --bootstrap-server localhost:9092 --topic sensor-readings --max-messages 2
```
Raw JSON sensor messages in Kafka. Some values are `null`: the sensors are imperfect on purpose.

```powershell
docker compose logs spark --tail 5
```
Spark processes one micro-batch after another.

```powershell
docker compose exec mongodb mongosh maintenance --quiet --eval "db.alerts.findOne()"
```
The result in MongoDB: a risk, the likely fault and a corrective action.

## 3. The code (2 min)

| File | What to show |
|---|---|
| `producer/producer.py` | `send()`: the machine id is the Kafka key, so each machine's readings stay in order |
| `spark/streaming_job.py` | `main()`: `readStream` from Kafka → `featurize` → `foreachBatch` |
| `spark/features.py` | `add_features()`: rolling means and 24 h changes from a small state per machine |
| `spark/streaming_job.py` | `Scorer`: loads the Phase 1 `PipelineModel` and explains each score |
| `spark/alerts.py` | `step()`: when an alert opens, and which action it recommends |

## 4. The dashboard (2 min)

* **Live risk**: the numbers move every few seconds. Pick the machine at the top and show which sensor is drifting.
* **Corrective actions**: what to repair, why, and how soon. "Latest failures" compares prediction and reality.
* **Insights**: which fault, machine type and site cause the most trouble, and what to change.

## Likely questions

**Why Kafka and not directly Spark?** Kafka stores the messages. If Spark stops, nothing is lost: it continues where it
left off. Show it: `docker compose stop spark`, wait 20 seconds, `docker compose start spark`. The dashboard catches up.

**How does the stream compute a 24-hour average?** Spark keeps the last 24 readings of every machine in its state store.
A test checks that the result equals the Phase 1 batch features.

**Why Logistic Regression if XGBoost scored higher?** It was the best Spark MLlib model of Phase 1 (PR-AUC 0.89 against
0.93 for XGBoost). It runs natively in Spark, as the architecture asks, and each score can be explained exactly.

**What happens if a batch is processed twice?** Every document has a fixed id (machine + hour), so it is overwritten,
not duplicated.

**Is the data real?** No. It is simulated with the Phase 1 generator, but with new machines the model has never seen.
That is why the results are better than they would be in a real factory.

**Why not Power BI?** The task allows any tool. Power BI needs an extra connector for MongoDB and refreshes on a
schedule; this dashboard reads MongoDB directly every 2 seconds.
