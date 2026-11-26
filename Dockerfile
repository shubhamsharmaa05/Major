FROM python:3.12-slim

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PORT=7860 \
    PIP_NO_CACHE_DIR=1

WORKDIR /app

RUN apt-get update && apt-get install -y --no-install-recommends \
    build-essential \
    curl \
    && rm -rf /var/lib/apt/lists/*

COPY requirements.txt .
RUN pip install --upgrade pip && \
    pip install -r requirements.txt && \
    python -m spacy download en_core_web_sm

COPY app/ ./app/
COPY scripts/ ./scripts/
COPY graphrag_full.py .

RUN mkdir -p /app/graphrag_work && chmod -R 777 /app

EXPOSE 7860

CMD ["python", "scripts/bootstrap_and_run.py"]
