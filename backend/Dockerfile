FROM python:3.12-slim

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PIP_NO_CACHE_DIR=1 \
    FASTEMBED_CACHE_PATH=/models

WORKDIR /app
COPY pyproject.toml ./
RUN pip install --no-cache-dir \
      "fastapi==0.162.5" "uvicorn[standard]==0.54.0" "qdrant-client==1.20.1" \
      "fastembed==0.9.1" "numpy==2.2.6" "pydantic-settings==2.15.0"

COPY app ./app
COPY data ./data

# Bake both models into the image: a cold container should not wait on a 130 MB download.
RUN python -c "from app.config import settings; from app.embed import Embedder; Embedder(settings.dense_model, settings.rerank_model)"

EXPOSE 8000
CMD ["uvicorn", "app.api:app", "--host", "0.0.0.0", "--port", "8000"]
