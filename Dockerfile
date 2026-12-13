# The base image is pinned by digest. The all-zero digest below is a marker, not a real image: run
#     python scripts/pin_base_image.py
# once (it asks Docker for the current digest of python:3.13-slim and writes it into both FROM lines).

# ---- stage 1: install the hash-locked dependencies into a virtual environment (nothing from here but /opt/venv is copied on)
FROM python:3.13-slim@sha256:168d3a5d10f2152f8e8d77b6843ac82c22a846cfefeef7afdf9aa630404e82a7 AS builder
ENV PIP_DISABLE_PIP_VERSION_CHECK=1 PIP_NO_CACHE_DIR=1
WORKDIR /build
COPY requirements.lock ./
RUN python -m venv /opt/venv \
 && /opt/venv/bin/pip install --require-hashes --no-deps --only-binary=:all: -r requirements.lock

# ---- stage 2: the runtime image
FROM python:3.13-slim@sha256:168d3a5d10f2152f8e8d77b6843ac82c22a846cfefeef7afdf9aa630404e82a7 AS runtime
# the sha256 of the model file (models/serving/metadata.json, artifact_sha256); the build stops without it
ARG MODEL_ARTIFACT_SHA256
LABEL org.opencontainers.image.title="tweetclf" \
      org.opencontainers.image.description="Disaster-tweet classifier service" \
      tweetclf.model_artifact_sha256="${MODEL_ARTIFACT_SHA256}"

# operating-system security updates published after the base image was built (Trivy fails on fixed high/critical findings)
RUN apt-get update \
 && apt-get upgrade -y --no-install-recommends \
 && apt-get clean \
 && rm -rf /var/lib/apt/lists/*

RUN groupadd --system --gid 10001 app \
 && useradd --system --uid 10001 --gid app --no-create-home --home-dir /nonexistent --shell /usr/sbin/nologin app

COPY --from=builder /opt/venv /opt/venv
# pip is needed only to build: it is removed from the runtime image (it bundles its own older urllib3, msgpack and setuptools)
RUN python -m pip uninstall -y pip \
 && rm -rf /opt/venv/lib/python3.13/site-packages/pip /opt/venv/lib/python3.13/site-packages/pip-*.dist-info /opt/venv/bin/pip /opt/venv/bin/pip3 /opt/venv/bin/pip3.13
WORKDIR /app
COPY src ./src
COPY gunicorn.conf.py ./
COPY models/serving ./models/serving
COPY reports/results.json ./reports/results.json
COPY scripts/verify_model.py scripts/healthcheck.py ./scripts/

# check 1 of 2: the model file is the pinned one (a wrong or damaged model stops the build)
RUN python scripts/verify_model.py --model-dir models/serving --expected "${MODEL_ARTIFACT_SHA256}"

# check 2 of 2: the service itself verifies the same hash every time it starts (TWEETCLF_EXPECTED_SHA256)
ENV PATH=/opt/venv/bin:$PATH \
    PYTHONPATH=/app/src \
    PYTHONUNBUFFERED=1 \
    PYTHONDONTWRITEBYTECODE=1 \
    PORT=8000 \
    WEB_CONCURRENCY=2 \
    TWEETCLF_MODEL_DIR=/app/models/serving \
    TWEETCLF_RESULTS_PATH=/app/reports/results.json \
    TWEETCLF_EXPECTED_SHA256=${MODEL_ARTIFACT_SHA256}

USER app
EXPOSE 8000
HEALTHCHECK --interval=10s --timeout=3s --start-period=20s --retries=3 CMD ["python", "/app/scripts/healthcheck.py"]
STOPSIGNAL SIGTERM
CMD ["gunicorn", "-c", "gunicorn.conf.py", "tweetclf.app.wsgi:app"]
