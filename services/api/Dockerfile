FROM ghcr.io/astral-sh/uv:0.6.4 AS uv
# Keep the CPU scorer dependencies cached across application source edits.
FROM python:3.12.11-slim-bookworm AS scorer-env
COPY --from=uv /uv /usr/local/bin/uv
ENV UV_LINK_MODE=copy
COPY ms3/serving-requirements.lock.txt /tmp/scorer-requirements.lock.txt
RUN uv venv /opt/ms3-env && uv pip sync --python /opt/ms3-env/bin/python \
    --index https://download.pytorch.org/whl/cpu --index-strategy unsafe-best-match \
    /tmp/scorer-requirements.lock.txt

FROM python:3.12.11-slim-bookworm AS runtime
COPY --from=uv /uv /usr/local/bin/uv
ENV PYTHONUNBUFFERED=1 UV_COMPILE_BYTECODE=1 UV_LINK_MODE=copy PYTHONPATH=/app
WORKDIR /app
COPY services/api/pyproject.toml services/api/uv.lock ./
RUN uv sync --frozen --no-dev --no-install-project
COPY shared /app/shared
COPY services/api /app/services/api
COPY data/sources.lock.json /app/data/sources.lock.json
ENV PATH="/app/.venv/bin:$PATH"
EXPOSE 8000
CMD ["uvicorn", "services.api.main:app", "--host", "0.0.0.0", "--port", "8000"]

# The matching release uses a separate environment for Transformers and CPU PyTorch.
FROM runtime AS local-moe
COPY --from=scorer-env /opt/ms3-env /opt/ms3-env
COPY ms3 /app/ms3
COPY data/ms3/matched/blind-lock.json /app/data/ms3/matched/blind-lock.json
COPY docs/ms3/matched-cloud/moe-4096-training-receipt.json docs/ms3/matched-cloud/final-matched-comparison.json /app/docs/ms3/matched-cloud/
CMD ["/bin/sh", "-ec", "python -m ms3.prepare_local_moe && exec uvicorn services.api.main:app --host 0.0.0.0 --port 8000"]

FROM runtime AS default
