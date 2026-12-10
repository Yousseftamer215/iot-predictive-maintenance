"""
One-off step between Phase 1 and Phase 2 (already done, the results are in models/).

Phase 1 saved the failure-risk model. The live pipeline also needs:
  1. the sensor medians per machine type (Phase 1 used them for imputation but did not save them)
  2. a failure-MODE classifier, so that an alert can say what to repair
     (multinomial logistic regression, MLlib, on the Phase 1 pipeline's scaled features)
  3. the failure rate actually observed for each risk band on the Phase 1 test set
  4. the average healthy machine of each type, to explain why a score is high

Run on the host with the Phase 1 environment, from the project folder:
    .\\.venv\\Scripts\\python.exe spark\\prepare_models.py
"""
import json
import os
import sys
from pathlib import Path

os.environ["SPARK_LOCAL_HOSTNAME"] = "localhost"
os.environ["PYSPARK_PYTHON"] = os.environ["PYSPARK_DRIVER_PYTHON"] = sys.executable

from pyspark.ml import PipelineModel
from pyspark.ml.classification import LogisticRegression
from pyspark.ml.functions import vector_to_array
from pyspark.ml.stat import Summarizer
from pyspark.sql import SparkSession, functions as F

from features import SENSORS

ROOT = Path(__file__).resolve().parent.parent
MODELS = ROOT / "models"
MODES = ["overheating", "bearing_wear", "pressure_leak", "electrical"]
BANDS = [0.0, 0.3, 0.5, 0.7, 0.9, 1.01]

spark = (SparkSession.builder.master("local[*]").appName("prepare-phase2-models")
         .config("spark.driver.memory", "6g").config("spark.driver.host", "localhost")
         .config("spark.sql.shuffle.partitions", "64").config("spark.sql.session.timeZone", "UTC")
         .config("spark.ui.showConsoleProgress", "false").getOrCreate())
spark.sparkContext.setLogLevel("ERROR")
raw = spark.read.parquet(str(ROOT / "data" / "raw")).withColumn("timestamp", F.col("timestamp").cast("timestamp"))

# 1. medians, computed exactly as in phase1.ipynb section 2.5
rows = raw.groupBy("machine_type").agg(
    *[F.percentile_approx(s, [0.25, 0.5, 0.75], 2000)[1].alias(s) for s in SENSORS]).collect()
medians = {r["machine_type"]: {s: r[s] for s in SENSORS} for r in rows}

# 2. failure-mode classifier: rows labelled 1, with the mode of the failure that follows within 24 h
events = raw.filter("failure = 1").select("machine_id", F.col("timestamp").alias("failed_at"), "failure_type").distinct()
risk_model = PipelineModel.load(str(MODELS / "spark_best_pipeline"))


def labelled(split):
    df = spark.read.parquet(str(ROOT / "data" / "features_sampled" / f"split={split}")).filter("label = 1")
    hours = (F.col("failed_at").cast("long") - F.col("timestamp").cast("long")) / 3600
    mode_idx = F.array_position(F.array(*[F.lit(m) for m in MODES]), F.col("failure_type")) - 1
    joined = (df.join(F.broadcast(events), "machine_id").filter((hours >= 0) & (hours < 24))
                .withColumn("mode_idx", mode_idx.cast("double")))
    return risk_model.transform(joined).select("features", "mode_idx")


train, test = labelled("train").cache(), labelled("test").cache()
mode_model = LogisticRegression(featuresCol="features", labelCol="mode_idx", family="multinomial",
                                predictionCol="mode_pred", probabilityCol="mode_prob", rawPredictionCol="mode_raw",
                                regParam=0.001, maxIter=100).fit(train)
mode_model.write().overwrite().save(str(MODELS / "failure_mode_model"))
pred = mode_model.transform(test).groupBy("mode_idx", "mode_pred").count().collect()
confusion = [[0] * 4 for _ in MODES]
for r in pred:
    confusion[int(r["mode_idx"])][int(r["mode_pred"])] = r["count"]
total = sum(map(sum, confusion))
accuracy = sum(confusion[i][i] for i in range(4)) / total
print(f"failure-mode model: {train.count():,} train rows, {total:,} test rows, accuracy {accuracy:.3f}")
for m, row in zip(MODES, confusion):
    print(f"  {m:14s} recall {row[MODES.index(m)] / sum(row):.3f}  {row}")

# 3. what a risk score means in practice (test set = natural class balance)
scored = (risk_model.transform(spark.read.parquet(str(ROOT / "data" / "features_sampled" / "split=test")))
          .select("label", vector_to_array("probability")[1].alias("risk")))
bands = []
for lo, hi in zip(BANDS, BANDS[1:]):
    r = scored.filter((F.col("risk") >= lo) & (F.col("risk") < hi)).agg(F.count("*").alias("n"), F.avg("label").alias("p")).head()
    bands.append({"from": lo, "to": min(hi, 1.0), "rows": r["n"], "observed_failure_rate": round(r["p"], 4)})
    print(f"  risk {lo:.1f}-{min(hi, 1.0):.1f}: {r['n']:>9,} rows, {r['p']:.1%} failed within 24 h")

# 4. the average healthy machine of each type (scaled features): the reference for explaining a score
healthy = (risk_model.transform(spark.read.parquet(str(ROOT / "data" / "features_sampled" / "split=test")).filter("label = 0"))
           .groupBy("machine_type").agg(Summarizer.mean(F.col("features")).alias("mean")).collect())
reference = {r["machine_type"]: [round(float(v), 6) for v in r["mean"]] for r in healthy}

json.dump({"medians": medians, "healthy_reference": reference, "modes": MODES, "mode_accuracy": round(accuracy, 4),
           "mode_confusion": confusion, "risk_bands": bands},
          open(MODELS / "phase2_metadata.json", "w"), indent=2)
spark.stop()
