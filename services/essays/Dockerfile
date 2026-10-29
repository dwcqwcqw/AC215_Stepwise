FROM ghcr.io/astral-sh/uv:0.6.4 AS uv
FROM python:3.12.11-slim-bookworm
COPY --from=uv /uv /usr/local/bin/uv
ENV PYTHONUNBUFFERED=1 UV_COMPILE_BYTECODE=1 UV_LINK_MODE=copy PYTHONPATH=/app
WORKDIR /app
COPY services/essays/pyproject.toml services/essays/uv.lock ./
RUN uv sync --locked --no-dev --no-install-project
COPY shared /app/shared
COPY services/essays /app/services/essays
COPY data/ms3/sources.lock.json /app/data/ms3/sources.lock.json
COPY data/ms3/prompt_merges.json /app/data/ms3/prompt_merges.json
ENV PATH="/app/.venv/bin:$PATH"
CMD ["python", "services/essays/main.py"]
