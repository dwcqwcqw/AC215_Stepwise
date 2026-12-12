FROM python:3.12-slim
WORKDIR /app
COPY ms3/requirements.lock.txt /app/ms3/requirements.lock.txt
RUN pip install --no-cache-dir -r ms3/requirements.lock.txt
COPY ms3 /app/ms3
COPY data/ms3 /app/data/ms3
ENV PYTHONUNBUFFERED=1 TOKENIZERS_PARALLELISM=false
ENV NVIDIA_VISIBLE_DEVICES=all NVIDIA_DRIVER_CAPABILITIES=compute,utility
ENV LD_LIBRARY_PATH=/usr/local/nvidia/lib64:/usr/local/nvidia/lib
ENTRYPOINT ["python", "-m", "ms3.job"]
