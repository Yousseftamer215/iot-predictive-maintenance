FROM python:3.11-slim-bookworm
ARG PIP_INDEX_URL=https://pypi.org/simple
# Slow or unstable connection: resume broken downloads and keep finished ones between builds
RUN --mount=type=cache,target=/root/.cache/pip pip install -q -i $PIP_INDEX_URL --upgrade pip \
    && pip install -i $PIP_INDEX_URL --timeout 60 --retries 10 --resume-retries 30 --progress-bar off \
    streamlit==1.68.0 altair==6.4.0 pandas==2.3.3 pymongo==4.20.2
WORKDIR /app
COPY .streamlit ./.streamlit
COPY app.py ./
CMD ["streamlit", "run", "app.py"]
