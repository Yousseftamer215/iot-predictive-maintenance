FROM python:3.11-slim-bookworm
# Slow PyPI? docker compose build --build-arg PIP_INDEX_URL=https://mirrors.aliyun.com/pypi/simple/
ARG PIP_INDEX_URL=https://pypi.org/simple
# Slow or unstable connection: resume broken downloads and keep finished ones between builds
RUN --mount=type=cache,target=/root/.cache/pip pip install -q -i $PIP_INDEX_URL --upgrade pip \
    && pip install -i $PIP_INDEX_URL --timeout 60 --retries 10 --resume-retries 30 --progress-bar off \
    numpy==2.4.6 pandas==2.3.3 pyarrow==26.0.1 confluent-kafka==2.16.2
WORKDIR /app
COPY generate_data.py producer/producer.py ./
CMD ["python", "-u", "producer.py"]
