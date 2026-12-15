FROM python:3.11-slim

ENV PYTHONDONTWRITEBYTECODE=1 PYTHONUNBUFFERED=1 PYTHONPATH=/app/core:/app
WORKDIR /app

COPY training/requirements.txt /app/training/requirements.txt
RUN pip install --no-cache-dir -r /app/training/requirements.txt

COPY core /app/core
COPY data /app/data
COPY training /app/training

CMD ["python", "training/train.py"]
