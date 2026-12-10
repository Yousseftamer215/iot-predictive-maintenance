# Real-Time IoT Predictive Maintenance (Big Data Project)

Predict whether an industrial machine (pump, compressor, turbine, motor) will **fail within the next 24 hours**
from its IoT sensor readings, and tell the maintenance team **what to repair and how soon**.

* **Phase 1**: data exploration, feature engineering, model comparison, Spark tuning, GPU benchmark and SHAP, in [phase1.ipynb](phase1.ipynb).
* **Phase 2**: the Phase 1 model running live on a stream, with a real-time dashboard. Everything runs in Docker.

# Phase 2: streaming pipeline

```mermaid
flowchart LR
    A["Data sources<br/>60 simulated machines"] --> B["Ingestion<br/>Kafka"]
    B --> C["Processing<br/>Spark Streaming + MLlib"]
    C --> D["Storage<br/>MongoDB"]
    D --> E["Visualization<br/>real-time dashboard"]
```

| Stage | Service | What it does |
|---|---|---|
| Data sources | [producer](producer/producer.py) | Simulates 60 new machines with the Phase 1 generator. Sends one simulated hour every 2 seconds. |
| Ingestion | `kafka` | Topic `sensor-readings`, 3 partitions, keyed by machine so that readings stay in order. |
| Processing | [spark](spark/streaming_job.py) | Reads Kafka, removes duplicates and spikes, fills gaps, computes the 56 Phase 1 features from a state per machine, then applies two MLlib models: failure risk (Phase 1) and fault type (new). |
| Storage | `mongodb` | Collections `readings`, `machines`, `alerts`, `failures`, `batches`. |
| Visualization | [dashboard](dashboard/app.py) | Streamlit. Refreshes every 2 seconds. |

## Run it

You need only [Docker Desktop](https://www.docker.com/products/docker-desktop/).

```powershell
docker compose up -d --build
```

The first build downloads about 1 GB. After about a minute, open:

* dashboard: http://localhost:8501
* Spark UI: http://localhost:4040

| Command | Effect |
|---|---|
| `docker compose logs -f spark` | follow the micro-batches |
| `docker compose stop` / `start` | pause / continue where it stopped |
| `docker compose down -v` | stop and delete all data (clean start) |

Options: set `MACHINES` (default 60) or `SECONDS_PER_HOUR` (default 2) before starting, for example
`$env:SECONDS_PER_HOUR = "1"`. If PyPI is slow, build with
`docker compose build --build-arg PIP_INDEX_URL=https://mirrors.aliyun.com/pypi/simple/`.

## From a risk score to a corrective action

1. The **risk model** (Phase 1 logistic regression) scores every reading from 0 to 1.
2. An **alert** opens when the risk is at least 0.5 for three readings in a row. It closes when the machine fails, or
   when the risk stays below 0.3 for six readings.
3. The **fault model** names the likely fault, which selects the corrective action. The reason shown is the sensors that
   raised the score most, compared with a healthy machine of the same type.
4. The **priority** follows the risk score. On the Phase 1 test set, the score means:

| Risk score | Readings followed by a failure within 24 h | Priority |
|---|---|---|
| 0.9 to 1.0 | 87.1% | P1: stop and inspect within 4 h |
| 0.7 to 0.9 | 41.1% | P2: inspect within 8 h |
| 0.5 to 0.7 | 28.6% | P3: inspect within 24 h |
| 0.3 to 0.5 | 15.1% | no alert |
| below 0.3 | 0.1% | no alert |

## Results

Measured offline on one simulated year of the 60 live machines, which were not in the training data
([evaluate_alerts.py](spark/evaluate_alerts.py)):

| Alert after | Failures predicted at least 1 h ahead | Median warning | False alerts |
|---|---|---|---|
| 1 high reading | 421 of 421 | 31 h | 30.0% |
| 2 in a row | 421 of 421 | 27 h | 10.2% |
| **3 in a row (used)** | **99.8%** | **25 h** | **5.0%** |

* The fault model names the right fault for 97.1% of the pre-failure readings in the Phase 1 test period.
* The streaming features equal the Phase 1 batch features ([test_features.py](tests/test_features.py)).

The data is synthetic and every simulated failure announces itself through the sensors, so expect lower scores on a real plant.

## Phase 2 files

```
docker-compose.yml            all services
producer/producer.py          IoT data source -> Kafka
spark/streaming_job.py        Kafka -> features -> MLlib -> MongoDB
spark/features.py             Phase 1 features, computed on a stream
spark/alerts.py               alert rules and corrective actions
spark/prepare_models.py       one-off: trains the fault model, saves medians and risk bands (already run)
spark/evaluate_alerts.py      one-off: compares alert rules
dashboard/app.py              real-time dashboard
models/                       models from both phases
tests/                        python -m pytest tests
```

The steps for the live presentation are in [DEMO.md](DEMO.md).

# Phase 1: analysis and models

Data engineering, EDA and the MLlib models run on **Apache Spark** (local mode). The CPU-vs-GPU comparison uses
**XGBoost on an NVIDIA RTX 3060**, and the best model is explained with **SHAP**.

## Project structure

```
bigdata-project/
├── generate_data.py        # synthetic dataset generator (>= 3 GB Parquet, written in chunks)
├── phase1.ipynb            # the full Phase 1 analysis (run with the "bigdata-env" kernel)
├── requirements.txt        # pinned Python dependencies
├── phase1.pdf              # assignment requirements
├── data/
│   ├── raw/                # generated dataset: part-00000.parquet ... (created by generate_data.py)
│   ├── features_sampled/   # engineered features, split=train / split=test (created by the notebook)
│   └── *.csv               # benchmark & model-comparison results (created by the notebook)
├── figures/                # every chart of the notebook as PNG
└── models/                 # saved models for Phase 2
    ├── spark_best_pipeline/    # Spark ML PipelineModel (encoders + scaler + classifier)
    ├── xgb_model.json          # XGBoost model (portable JSON format)
    ├── xgb_model.joblib        # XGBoost scikit-learn wrapper (joblib)
    └── model_metadata.json     # feature order, category levels, threshold, test metrics
```

## Requirement → notebook section

| Phase 1 requirement | Notebook section |
|---|---|
| Business problem & data description | §1 |
| Exploratory Data Analysis | §2 (distributions, missing values, duplicates, class balance, outliers, correlations, pre-failure patterns) |
| Data preparation | §3 (dedup, spike removal, forward-fill imputation, rolling/lag features, encoding, scaling, time-based split) |
| ≥ 3 classification models, same protocol | §4 (Logistic Regression, Random Forest, GBT; plus XGBoost in §7.1) |
| Accuracy, Precision, Recall, F1, confusion matrix, ROC-AUC, PR-AUC | §5 (+ ROC/PR curves and comparison table) |
| Spark optimization benchmarks | §6 (partitions, repartition vs coalesce, caching, shuffle partitions, AQE, broadcast join) |
| CPU vs GPU benchmark | §7 (XGBoost `device="cpu"` vs `device="cuda"`, setup and limitations) |
| Explainable AI (SHAP) | §8 (beeswarm, bar plot, single-prediction waterfall, sampling notes) |
| Model saved for Phase 2 | §9 (save + reload + predict) |

## The dataset

`generate_data.py` simulates 2,500 machines × 2 years of hourly readings (~44 M rows, **~3.3 GB of Parquet**):

* static attributes: machine type, manufacturer, site, age, preventive-maintenance interval
* 10 sensors: temperature, vibration, pressure, rpm, voltage, current, lubricant level, ambient temperature, humidity, operating load, plus controller error counts
* maintenance history: hours since maintenance, maintenance count, past failures
* failures drawn from a hazard rate that grows with age and time since maintenance. There are 4 failure modes
  (overheating, bearing wear, pressure leak, electrical), each with its own sensor signature that ramps up 24–96 h before the failure
* target `failure_within_24h`, ~1.8 % positive (class imbalance)
* injected data-quality issues: 1–3 % missing values per sensor, multi-hour sensor drop-outs, ~0.1 % spikes, ~0.05 % duplicated rows

## Results (full run, 43.8 M rows)

| Model | Precision | Recall | F1 | ROC-AUC | PR-AUC | Train time |
|---|---|---|---|---|---|---|
| Logistic Regression (Spark) | 0.736 | 0.894 | 0.807 | 0.988 | 0.890 | 29 s |
| Random Forest (Spark) | 0.719 | 0.881 | 0.792 | 0.983 | 0.873 | 100 s |
| GBT (Spark) | 0.676 | 0.903 | 0.773 | 0.986 | 0.868 | 153 s |
| **XGBoost (GPU)** | 0.720 | **0.926** | **0.811** | **0.992** | **0.932** | **10 s** |

* XGBoost on the RTX 3060 trains **4.2× faster** than on 16 CPU threads, and computes SHAP values **14× faster**.
* Spark tuning: AQE 2× faster than a bad static shuffle setting, broadcast join 2× faster than sort-merge join,
  `coalesce` 3× faster than `repartition`. Caching only pays off after ~5 reuses.
* The feature pipeline (dedup, spike removal, imputation, 37 rolling/lag features) runs over 43.8 M rows in ~4.5 min with a single shuffle.

## Setup (Windows 11)

Already done on this PC. To reproduce on another machine:

1. **Install Python 3.11 and Java 17**
   ```powershell
   winget install -e --id Python.Python.3.11
   winget install -e --id Microsoft.OpenJDK.17
   ```
2. **Hadoop binaries for Spark on Windows**: put `winutils.exe` and `hadoop.dll`
   (from https://github.com/cdarlint/winutils, folder `hadoop-3.3.6/bin`) into `C:\hadoop\bin`.
3. **User environment variables** (open a *new* terminal / restart VS Code afterwards):
   ```powershell
   [Environment]::SetEnvironmentVariable("JAVA_HOME", "C:\Program Files\Microsoft\jdk-17.0.21.103-hotspot", "User")
   [Environment]::SetEnvironmentVariable("HADOOP_HOME", "C:\hadoop", "User")
   [Environment]::SetEnvironmentVariable("SPARK_LOCAL_HOSTNAME", "localhost", "User")
   # and add %JAVA_HOME%\bin and C:\hadoop\bin to the user PATH
   ```
   `SPARK_LOCAL_HOSTNAME=localhost` is needed because Spark rejects hostnames that contain `_`.
4. **Virtual environment + packages**
   ```powershell
   py -3.11 -m venv .venv
   .\.venv\Scripts\python.exe -m pip install -r requirements.txt
   ```
   If PyPI downloads are slow, add `-i https://mirrors.aliyun.com/pypi/simple/` (a public PyPI mirror).
   The `xgboost` wheel for Windows ships with CUDA support. Only an NVIDIA driver is needed, no CUDA toolkit.
5. **Jupyter kernel**
   ```powershell
   .\.venv\Scripts\python.exe -m ipykernel install --user --name bigdata-env --display-name "bigdata-env"
   ```
6. **VS Code extensions:** *Python* (`ms-python.python`) and *Jupyter* (`ms-toolsai.jupyter`).

## How to run

```powershell
# 1. generate the dataset (~4 min, 3.3 GB in data\raw)
.\.venv\Scripts\python.exe generate_data.py            # options: --target-gb 3.3 --seed 42

# 2. open phase1.ipynb in VS Code, pick the "bigdata-env" kernel, then "Run All"
#    or run it headless:
.\.venv\Scripts\jupyter.exe nbconvert --to notebook --execute --inplace phase1.ipynb --ExecutePreprocessor.timeout=-1
```

A full run of the notebook takes roughly 30–45 minutes on a Ryzen 7 5800H / 16 GB laptop. Most of the time goes to
the feature pipeline over 44 M rows, Random Forest / GBT training, and the Spark benchmarks.

**Quick test on a small dataset:**
```powershell
.\.venv\Scripts\python.exe generate_data.py --target-gb 0.25 --out data\raw_small
$env:PDM_DATA="data\raw_small"; $env:PDM_WORK="data\work_small"; $env:PDM_FIGS="data\work_small\figs"; $env:PDM_MODELS="data\work_small\models"
.\.venv\Scripts\jupyter.exe nbconvert --to notebook --execute phase1.ipynb --output phase1_small.ipynb
```

## Spark configuration (laptop: 8 cores / 16 threads, 16 GB RAM)

| Setting | Value | Reason |
|---|---|---|
| master | `local[*]` | 16 parallel tasks |
| `spark.driver.memory` | `8g` | about half the RAM. In local mode the driver is also the executor |
| `spark.sql.shuffle.partitions` | `64` | 4× cores instead of the default 200 (see benchmark §6.4) |
| `spark.sql.adaptive.enabled` | `true` | coalesces shuffle partitions and picks join strategies at runtime (§6.5) |
| `spark.sql.execution.arrow.pyspark.enabled` | `true` | fast Spark → pandas conversion |

## Using the saved models

```python
from pyspark.ml import PipelineModel
model = PipelineModel.load("models/spark_best_pipeline")
scored = model.transform(features_df)          # features_df: same columns as data/features_sampled
scored.select("machine_id", "timestamp", "probability", "prediction").show()

import xgboost as xgb, json
meta = json.load(open("models/model_metadata.json"))
clf = xgb.XGBClassifier(); clf.load_model("models/xgb_model.json")
proba = clf.predict_proba(X[meta["xgb_features"]])[:, 1]
```

## Known limitations

* The data is synthetic, so absolute scores are higher than they would be on a real plant.
* RAPIDS (cuDF/cuML) and the RAPIDS Accelerator for Spark do not run natively on Windows (Linux/WSL2 only). The GPU
  is therefore used through XGBoost, not through Spark itself.
* At shutdown Spark on Windows sometimes logs `Failed to delete temp dir` warnings. They are harmless.
