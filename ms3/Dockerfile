FROM python:3.12-slim
WORKDIR /app
COPY ms3/requirements.txt /app/ms3/requirements.txt
RUN pip install --no-cache-dir -r ms3/requirements.txt
COPY ms3 /app/ms3
ENV PYTHONUNBUFFERED=1 TOKENIZERS_PARALLELISM=false
ENTRYPOINT ["python", "-m", "ms3.job"]
