FROM python:3.12-slim
WORKDIR /app
COPY ms3/requirements.lock.txt /app/ms3/requirements.lock.txt
RUN pip install --no-cache-dir -r ms3/requirements.lock.txt
COPY ms3 /app/ms3
ENV PYTHONUNBUFFERED=1 TOKENIZERS_PARALLELISM=false
ENTRYPOINT ["python", "-m", "ms3.job"]
