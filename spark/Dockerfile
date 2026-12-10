# Same Python, Java and Spark versions as Phase 1, so the saved model loads unchanged.
FROM python:3.11-slim-bookworm
RUN apt-get update && apt-get install -y --no-install-recommends openjdk-17-jre-headless procps \
    && rm -rf /var/lib/apt/lists/*
ARG PIP_INDEX_URL=https://pypi.org/simple
# Slow or unstable connection: resume broken downloads and keep finished ones between builds
# PySpark (456 MB) is taken from spark/packages if a copy is there
RUN --mount=type=cache,target=/root/.cache/pip --mount=type=bind,source=packages,target=/packages \
    pip install -q -i $PIP_INDEX_URL --upgrade pip \
    && pip install -i $PIP_INDEX_URL --timeout 60 --retries 10 --resume-retries 30 --progress-bar off \
    "$(ls /packages/pyspark-4.3.0.tar.gz 2>/dev/null || echo pyspark==4.3.0)" numpy==2.4.6 pandas==2.3.3 pyarrow==26.0.1 pymongo==4.20.2

# Download the Kafka connector while building, so that starting needs no internet
RUN echo "print('connector ready')" > /tmp/warm.py \
    && spark-submit --packages org.apache.spark:spark-sql-kafka-0-10_2.13:4.3.0 \
       --conf spark.jars.ivy=/tmp/ivy /tmp/warm.py \
    && cp /tmp/ivy/jars/*.jar "$(python -c 'import pyspark; print(pyspark.__path__[0])')/jars/" \
    && rm -rf /tmp/ivy /tmp/warm.py

WORKDIR /app
# Spark's Python workers import features.py too
ENV PYTHONPATH=/app PYTHONWARNINGS=ignore::FutureWarning
COPY features.py alerts.py streaming_job.py ./
CMD ["spark-submit", "--master", "local[4]", "--driver-memory", "2g", "streaming_job.py"]
