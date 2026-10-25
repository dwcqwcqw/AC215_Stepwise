FROM ghcr.io/astral-sh/uv:0.6.4 AS uv
FROM python:3.12.11-slim-bookworm
COPY --from=uv /uv /usr/local/bin/uv
ENV PYTHONUNBUFFERED=1 UV_COMPILE_BYTECODE=1 UV_LINK_MODE=copy PYTHONPATH=/app
WORKDIR /app
COPY services/train/pyproject.toml services/train/uv.lock ./
RUN uv sync --locked --no-dev --no-install-project
COPY shared /app/shared
COPY services/train /app/services/train
ENV PATH="/app/.venv/bin:$PATH"
CMD ["python", "services/train/train.py", "--config", "services/train/configs/qwen3-4b-lora.yaml"]
