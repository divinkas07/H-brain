FROM python:3.11-slim

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PIP_NO_CACHE_DIR=1 \
    TEMP_DIR=/tmp/branham

WORKDIR /app

# System dependencies required by PyMuPDF / lxml / sentence-transformers
RUN apt-get update && apt-get install -y --no-install-recommends \
    build-essential \
    libmupdf-dev \
    && rm -rf /var/lib/apt/lists/*

COPY requirements.txt .
# Install CPU-only PyTorch first to avoid downloading ~3 GB of unused CUDA wheels
RUN pip install --upgrade pip \
    && pip install --no-cache-dir torch --index-url https://download.pytorch.org/whl/cpu \
    && pip install --no-cache-dir -r requirements.txt

COPY app ./app
COPY migrations ./migrations

# Non-root user for cloud deployment (Render / Railway)
RUN useradd --create-home --shell /bin/bash worker \
    && mkdir -p /tmp/branham \
    && chown -R worker:worker /app /tmp/branham

USER worker

EXPOSE 10000

ENTRYPOINT ["python", "-m", "app.main"]
CMD ["serve"]
