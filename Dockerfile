FROM python:3.12-slim AS build

RUN apt-get update \
    && apt-get install -y --no-install-recommends build-essential curl ca-certificates \
    && rm -rf /var/lib/apt/lists/* \
    && curl -sSf https://sh.rustup.rs | sh -s -- -y --profile minimal
ENV PATH=/root/.cargo/bin:$PATH

WORKDIR /src
COPY pyproject.toml README.md ./
COPY native ./native
COPY markovbot ./markovbot
RUN pip install --no-cache-dir "maturin>=1.9,<2" \
    && maturin build --release --out /wheels

FROM python:3.12-slim

ENV PYTHONUNBUFFERED=1 \
    PIP_NO_CACHE_DIR=1 \
    PIP_DISABLE_PIP_VERSION_CHECK=1 \
    MIRROR_DIR=/data

COPY --from=build /wheels /wheels
RUN pip install /wheels/*.whl && rm -rf /wheels

# The local mirror (SQLite + embedding matrix); keep it across restarts
# or the bot re-downloads everything from Postgres.
VOLUME /data

# Ingestion API settings (api.toml is not committed). The bracket makes the
# copy optional: without the file the API stays off.
COPY api.example.toml api.tom[l] /etc/markovbot/
EXPOSE 8787

CMD ["python", "-m", "markovbot"]
